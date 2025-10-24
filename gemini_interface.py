import google.generativeai as genai
import google.api_core.exceptions
import threading
import json
import re
import time
import os
from PIL import Image # For type hinting and checks
import traceback # For detailed error logging
import cv2 # Needed for loading image into cache during discovery
import numpy as np # Needed by cv2

# Import necessary functions/variables from other modules
# --- v15.3: Corrected imports ---
# Import central config elements
from config_manager import (
    CONFIG, BOT_MEMORY, MEMORY_LOCK, save_config_file, _save_config_internal,
    GEMINI_ENABLED, GEMINI_MODEL, GEMINI_OPERATIONAL, get_game_window
)
# *** FIX: Moved imports to top level ***
# Need image recognition for validation and adding to cache
from image_recognition import TEMPLATE_CACHE, find_element_in_screenshot
# Need OCR for validation
from ocr_reader import read_ocr_region

# --- v15.3 Gemini Interface Module (Corrected Imports & Structure) ---

# Global flags controlled by config_manager's setup process
# GEMINI_ENABLED, GEMINI_MODEL, GEMINI_OPERATIONAL

def get_gemini_advice_threaded(screen_key, state_hash, screenshot_pil):
    """
    Launches the Gemini learning process in a background thread.
    Uses global BOT_MEMORY and MEMORY_LOCK from config_manager.
    """
    # Use the global flags directly
    global GEMINI_OPERATIONAL, GEMINI_ENABLED
    if not GEMINI_ENABLED or not GEMINI_OPERATIONAL:
        # print("DEBUG: Skipping Gemini advice thread (disabled or not operational)") # Debug
        return

    print(f"Launching 'Smart Brain' background task for state: {state_hash[:50]}...")

    strategy = "No strategy guide found."
    # Safely access config settings
    settings = CONFIG.get('settings', {})
    strategy_file = settings.get('strategy_file', 'strategy_guide_global.txt')
    screen_strategy_file = f"strategy_{screen_key}.txt" # Screen-specific strategy file name

    # Prefer screen-specific strategy if it exists
    if os.path.exists(screen_strategy_file):
        strategy_file = screen_strategy_file
        print(f"DEBUG: Using screen-specific strategy: {strategy_file}")
    elif os.path.exists(strategy_file):
         print(f"DEBUG: Using global strategy: {strategy_file}")
    else:
         print(f"DEBUG: No strategy file found ({strategy_file} or {screen_strategy_file})")


    try:
        # Ensure strategy file exists before trying to read
        if os.path.exists(strategy_file):
            with open(strategy_file, 'r', encoding='utf-8') as f:
                strategy = f.read()
    except Exception as e:
        print(f"Warning: Error reading strategy file '{strategy_file}': {e}")
        strategy = "Error reading strategy file." # Provide fallback message

    # Create and start the thread
    thread = threading.Thread(target=_learn_in_background,
                              args=(screen_key, state_hash, screenshot_pil, strategy),
                              daemon=True) # Daemon threads exit when main program exits
    thread.start()

def _learn_in_background(screen_key, state_hash, screenshot_pil, strategy):
    """Internal function executed by the learning thread. Uses global memory/lock."""
    # Access globals needed within the thread (imported from config_manager)
    global GEMINI_MODEL, GEMINI_OPERATIONAL, BOT_MEMORY, MEMORY_LOCK
    try:
        # Check image type before sending
        if not isinstance(screenshot_pil, Image.Image):
             print("Smart Brain Error (Thread): Invalid image type provided.")
             return
        # Ensure the model is initialized
        if GEMINI_MODEL is None:
             print("Smart Brain Error (Thread): Gemini model not initialized.")
             GEMINI_OPERATIONAL = False # Mark as non-operational
             return


        prompt = [
            f"Analyze 'Revolution Idle' screen ('{screen_key}'). Goal: prestige fast.",
            f"Strategy Hints: {strategy}", # Provide strategy context
            f"Available Buttons/State: {state_hash.replace('_', ', ')}",
            "What's the single best action key (like 'unite_button', 'gen_1', 'main_tab') to click for max progress?",
            "Give reward score (0.0-1.0).",
            "Format REQUIRED: ACTION: CLICK_ACTION_KEY, REWARD: 0.8"
        ]

        print(f"DEBUG: Sending learning prompt to Gemini (Thread ID: {threading.get_ident()})...")
        request_options = {"timeout": 60} # 60 second timeout for API call
        response = GEMINI_MODEL.generate_content([*prompt, screenshot_pil], request_options=request_options)

        action, reward = "WAIT", 0.0
        text = response.text.strip()
        action_match = re.search(r"ACTION:\s*([\w_]+)", text) # Allow optional space
        reward_match = re.search(r"REWARD:\s*([\d.]+)", text) # Allow optional space

        if action_match: action = action_match.group(1).strip()
        try:
            if reward_match: reward = float(reward_match.group(1))
            # Clamp reward between 0.0 and 1.0
            reward = max(0.0, min(1.0, reward))
        except ValueError:
             print(f"Smart Brain Warning (Thread): Could not parse reward value from '{reward_match.group(1) if reward_match else 'N/A'}'")
             reward = 0.0 # Default reward on parsing error

        # Validate action format before saving
        # Action should start with CLICK_ or be WAIT
        if (action.startswith("CLICK_") or action == "WAIT"):
            print(f"Smart Brain Learned (Thread ID: {threading.get_ident()}): State {state_hash[:50]} -> {action} (R: {reward:.2f})")
            # --- Safely update shared memory using the global lock ---
            with MEMORY_LOCK: # Use the imported lock
                if state_hash not in BOT_MEMORY: BOT_MEMORY[state_hash] = {}
                # Update only if action isn't learned via RL or is Gemini's own guess
                current_action_memory = BOT_MEMORY[state_hash].get(action, {})
                if current_action_memory.get("source") != "rl": # Don't overwrite RL data with Gemini's guess
                     BOT_MEMORY[state_hash][action] = {"reward": reward, "count": 1, "source": "gemini"}
                # No need to call save_bot_memory here, main loop saves periodically or on exit
        else:
            print(f"Smart Brain Error (Thread ID: {threading.get_ident()}): Invalid action format '{action}' in response: '{text}'")

    # Catch specific API errors for better feedback
    except google.api_core.exceptions.ResourceExhausted as e:
        print(f"Smart Brain Error (Thread ID: {threading.get_ident()}): Quota Exceeded. Disabling Smart Brain for this session. Error: {e}")
        GEMINI_OPERATIONAL = False # Disable for this session
    except google.api_core.exceptions.PermissionDenied as e:
        print(f"Smart Brain Error (Thread ID: {threading.get_ident()}): Permission Denied. Check API Key. Disabling Smart Brain. Error: {e}")
        GEMINI_OPERATIONAL = False # Disable for this session
    except google.api_core.exceptions.DeadlineExceeded:
         print(f"Smart Brain Error (Thread ID: {threading.get_ident()}): Request timed out. Check network connection.")
         # Don't disable permanently for timeouts, might be temporary
    except Exception as e:
        print(f"Smart Brain Error (Thread ID: {threading.get_ident()}): Unexpected error during learning. {e}")
        traceback.print_exc() # Print full traceback for unexpected errors
        # Optionally disable Gemini on generic errors too, but maybe retry first
        # GEMINI_OPERATIONAL = False

# *** FIX: Function signature is correct (2 args). The call in bot_logic.py was fixed. ***
def handle_unknown_screen(screenshot_pil, window):
    """
    Autonomous Setup: Discovers screen, buttons, OCR regions, and strategy.
    Uses simple text parsing for robustness. Uses global lock via save_config_file.
    """
    # Access globals needed
    global GEMINI_OPERATIONAL, GEMINI_ENABLED, GEMINI_MODEL, CONFIG, TEMPLATE_CACHE, MEMORY_LOCK
    print("\n" + "="*50)
    print("!! DISCOVERY PROTOCOL ACTIVATED !!")
    print("Encountered unknown screen. Analyzing...")
    print("Asking 'Smart Brain' (Gemini)...")

    if not GEMINI_ENABLED or not GEMINI_OPERATIONAL:
        print("CRITICAL: Gemini disabled or failed. Cannot discover."); return False
    if not isinstance(screenshot_pil, Image.Image):
         print("ERROR: Invalid screenshot provided to Discovery Protocol.")
         return False
    if window is None or not all(hasattr(window, attr) for attr in ['left', 'top']): # Need left/top for validation reads
         print("ERROR: Invalid window object provided to Discovery Protocol.")
         return False
    # Ensure model is initialized
    if GEMINI_MODEL is None:
         print("ERROR: Gemini model not initialized before Discovery.")
         GEMINI_OPERATIONAL = False
         return False


    try:
        # Check if this is the absolute first screen discovery
        # Use lock briefly to check CONFIG state safely
        with MEMORY_LOCK:
            # Check length excluding __comment__ keys if present
            is_first_run = sum(1 for k in CONFIG.get('screens', {}) if not k.startswith("__")) == 0

        # Construct the prompt for Gemini
        prompt = [
            "You are an AI game bot analyst for 'Revolution Idle'.",
            "Analyze the attached screenshot of an unknown game screen.",
            "Identify this screen, find ALL clickable buttons/elements, find important text displays (like 'currency', 'level'), and provide a strategy.",
            "Keys MUST be short, unique, snake_case (e.g., 'unite_button', 'gen_1', 'currency').",
            "Coordinates (x, y) MUST be the CENTER of the element relative to the screenshot.",
            "Width (w) and Height (h) MUST be the pixel dimensions.",
            "Response MUST follow this exact Markdown format:",
            "```",
            "SCREEN_KEY: short_snake_case_key",
            "STRATEGY_SUMMARY: 1-2 paragraph strategy for this specific screen.",
        ]
        # Ask for global strategy only on the very first discovery run
        if is_first_run:
            prompt.append("GLOBAL_STRATEGY: 3-4 paragraph game-wide prestige and upgrade guide.")
        # Add sections for buttons and OCR regions
        prompt.extend([
            "---BUTTONS---",
            "# List ALL clickable buttons/elements here",
            "key: example_button, x: 123, y: 456, w: 100, h: 50",
            "---OCR_REGIONS---",
            "# List ONLY important text displays for game state (currency, level, resources)",
            "key: currency, x: 123, y: 456, w: 100, h: 30",
            "```"
        ])

        print("DEBUG: Sending Discovery prompt...")
        request_options = {"timeout": 120} # Longer timeout for discovery analysis
        response = GEMINI_MODEL.generate_content([*prompt, screenshot_pil], request_options=request_options)
        analysis_text = response.text.replace("```", "").strip() # Clean response

        # --- Parse the Markdown Response ---
        analysis = {"buttons": [], "ocr_regions": []}
        current_section = None
        current_strategy = [] # Store multi-line strategy parts

        for line in analysis_text.splitlines():
            line = line.strip()
            if line.startswith("#") or not line: continue # Skip comments and empty lines

            # Handle multi-line strategy by appending until a new section starts
            if current_section == "strategy" and not (line.startswith("---") or line.startswith("GLOBAL_STRATEGY:")):
                 current_strategy.append(line)
                 continue # Append line to strategy and skip other checks

            if line.startswith("SCREEN_KEY:"):
                analysis['screen_key'] = line.split(":", 1)[1].strip()
                current_section = None # Reset section
            elif line.startswith("STRATEGY_SUMMARY:"):
                current_strategy = [line.split(":", 1)[1].strip()] # Start new strategy list
                current_section = "strategy"
            elif line.startswith("GLOBAL_STRATEGY:"):
                # Handle potential multi-line global strategy similarly if needed
                analysis['global_strategy'] = line.split(":", 1)[1].strip() # Assume single line for now
                current_section = None # Reset section
            elif line.startswith("---BUTTONS---"):
                if current_section == "strategy": analysis['strategy_summary'] = "\n".join(current_strategy) # Finalize strategy
                current_section = "buttons"
            elif line.startswith("---OCR_REGIONS---"):
                if current_section == "strategy": analysis['strategy_summary'] = "\n".join(current_strategy) # Finalize strategy
                current_section = "ocr_regions"
            elif line.startswith("key:"): # Assuming key: starts button/OCR lines
                data = {}
                try:
                    # More robust parsing allowing spaces around commas/colons
                    parts = [p.strip() for p in line.split(',')]
                    for part in parts:
                        key_val = part.split(':', 1)
                        if len(key_val) == 2:
                             key_str, val_str = key_val[0].strip(), key_val[1].strip()
                             # Sanitize key immediately
                             sanitized_key = re.sub(r'\W+', '_', val_str).lower() if key_str == 'key' else val_str
                             if key_str == 'key':
                                 data['key'] = sanitized_key
                             elif key_str in ['x', 'y', 'w', 'h']:
                                 data[key_str] = int(sanitized_key) # Convert value to int
                    # Validate required fields were found AND key is not empty
                    if 'key' in data and data['key'] and all(k in data for k in ['x','y','w','h']):
                        if current_section == "buttons": analysis['buttons'].append(data)
                        elif current_section == "ocr_regions": analysis['ocr_regions'].append(data)
                    else: print(f"Warning: Incomplete data parsed: {data} from line: {line}")
                except Exception as e: print(f"Warning: Failed parsing discovery line: {line} ({e})")

        # Finalize strategy summary if it was the last section
        if current_section == "strategy": analysis['strategy_summary'] = "\n".join(current_strategy)


        # Basic validation of parsed analysis
        if 'screen_key' not in analysis or not analysis['screen_key']:
            print(f"ERROR: Discovery parsing failed - missing SCREEN_KEY. Response:\n{analysis_text}"); return False
        # Sanitize the screen key itself
        analysis['screen_key'] = re.sub(r'\W+', '_', analysis['screen_key']).lower()
        if not analysis['screen_key']: analysis['screen_key'] = f"screen_{int(time.time())}" # Fallback

        print(f"Analysis complete. Identified screen: '{analysis['screen_key']}'")

        # --- Integrate New Knowledge (requires lock for CONFIG access) ---
        with MEMORY_LOCK: # Acquire lock before modifying shared CONFIG
            screen_key = analysis['screen_key']

            # Check if screen was somehow discovered by another thread while waiting for lock
            if screen_key in CONFIG.get('screens', {}):
                print(f"Screen '{screen_key}' discovered concurrently. Aborting redundant discovery."); return True

            # --- Save Strategies (File I/O can be outside lock, but safer inside for atomicity) ---
            if is_first_run and 'global_strategy' in analysis:
                save_path = CONFIG['settings']['strategy_file']
                try:
                    with open(save_path, 'w', encoding='utf-8') as f: f.write(analysis['global_strategy'])
                    print(f"Saved GLOBAL strategy: '{save_path}'")
                except Exception as e: print(f"ERROR saving global strategy: {e}")
            strategy = analysis.get('strategy_summary', 'No strategy.')
            strategy_file = f"strategy_{screen_key}.txt"
            try:
                with open(strategy_file, 'w', encoding='utf-8') as f: f.write(strategy)
                print(f"Saved SCREEN strategy: '{strategy_file}'")
            except Exception as e: print(f"ERROR saving screen strategy: {e}")

            # --- Ensure top-level CONFIG keys exist ---
            if 'all_buttons' not in CONFIG: CONFIG['all_buttons'] = {}
            if 'ocr_regions' not in CONFIG: CONFIG['ocr_regions'] = {}
            if 'screens' not in CONFIG: CONFIG['screens'] = {}
            if 'heuristic_priority' not in CONFIG: CONFIG['heuristic_priority'] = {}

            # --- Crop/Save Buttons & Update CONFIG ---
            image_folder = CONFIG['settings']['image_folder']
            os.makedirs(image_folder, exist_ok=True) # Ensure folder exists
            buttons_on_this_screen = []
            for button in analysis['buttons']:
                key = button['key'] # Already sanitized during parsing
                if not key: continue # Skip empty keys
                buttons_on_this_screen.append(key)

                x, y, w, h = button['x'], button['y'], button['w'], button['h']
                # Coords are relative to screenshot, convert center to top-left
                left = max(0, x - (w // 2))
                top = max(0, y - (h // 2))
                # Clamp bottom-right to screenshot dimensions
                right = min(screenshot_pil.width, left + w)
                bottom = min(screenshot_pil.height, top + h)
                # Recalculate width/height after clamping
                capture_w = right - left
                capture_h = bottom - top

                if capture_w <= 0 or capture_h <= 0:
                    print(f"Warning: Skipping button '{key}' due to invalid dimensions after clamping.")
                    continue

                try:
                    cropped_img = screenshot_pil.crop((left, top, right, bottom))
                    img_name = f"{key}.png"
                    save_path = os.path.join(image_folder, img_name)
                    # Image saving ok outside strict lock needed for CONFIG update
                    # Perform save operation outside the lock if possible, or make it quick
                    cropped_img.save(save_path)
                    print(f"  - Saved button '{key}': '{save_path}'")

                    # Update CONFIG (within lock)
                    if key not in CONFIG['all_buttons']:
                        CONFIG['all_buttons'][key] = {"image": img_name, "capture_width": capture_w, "capture_height": capture_h, "confidence": 0.85}

                    # Update TEMPLATE_CACHE immediately (within lock for safety)
                    # TEMPLATE_CACHE was imported at top level
                    TEMPLATE_CACHE[key] = cv2.cvtColor(np.array(cropped_img), cv2.COLOR_RGB2BGR)

                except Exception as e: print(f"  - ERROR saving or caching button '{key}': {e}")

            # --- Save New OCR Regions ---
            new_ocr_keys = []
            for region in analysis['ocr_regions']:
                key = region['key'] # Already sanitized
                if not key: continue
                x, y, w, h = region['x'], region['y'], region['w'], region['h']
                x_rel, y_rel = x - (w // 2), y - (h // 2) # Center to top-left relative to screenshot
                # Ensure non-negative coords before saving
                x_rel, y_rel = max(0, x_rel), max(0, y_rel)
                # Ensure width/height are positive
                if w <= 0 or h <= 0:
                     print(f"Warning: Skipping OCR region '{key}' due to invalid dimensions.")
                     continue
                CONFIG['ocr_regions'][key] = [x_rel, y_rel, w, h]
                new_ocr_keys.append(key)
                print(f"  - Saved OCR region '{key}'")

            # --- Add New Screen to Config ---
            if not buttons_on_this_screen:
                print("Warning: No valid buttons discovered for screen. Aborting screen add."); return False

            # Choose the first successfully added button as identifier
            identifier_key = None
            for btn_key in buttons_on_this_screen:
                 if btn_key in CONFIG['all_buttons']:
                      identifier_key = btn_key
                      break

            if identifier_key is None:
                 print(f"Error: No buttons were successfully saved for screen '{screen_key}'. Cannot add screen.")
                 return False

            identifier_image = CONFIG['all_buttons'][identifier_key]['image']

            CONFIG['screens'][screen_key] = {"identifier_image": identifier_image, "buttons_on_screen": buttons_on_this_screen}
            if screen_key not in CONFIG.get('heuristic_priority', {}):
                # Initialize heuristic priority if missing
                if 'heuristic_priority' not in CONFIG: CONFIG['heuristic_priority'] = {}
                CONFIG['heuristic_priority'][screen_key] = buttons_on_this_screen # Default priority: all discovered
            # Use internal save as lock is held
            _save_config_internal()

        # --- Validation (outside lock) ---
        print("\n--- Discovery Validation Report ---")
        validation_passed_btn = 0
        screenshot_cv2 = cv2.cvtColor(np.array(screenshot_pil), cv2.COLOR_RGB2BGR)
        # find_element_in_screenshot was imported at top level
        for key in buttons_on_this_screen:
            coords = find_element_in_screenshot(screenshot_cv2, key)
            print(f"  - [BUTTON] {'[PASS]' if coords else '[FAIL]'} Found '{key}'")
            if coords: validation_passed_btn += 1
        validation_passed_ocr = 0
        
        current_window = get_game_window() # Use the one from config_manager
        if current_window:
            # read_ocr_region was imported at top level
            for key in new_ocr_keys:
                read_val = read_ocr_region(current_window, key)
                print(f"  - [OCR]    {'[PASS]' if read_val != 0.0 else '[FAIL]'} Read '{key}': {read_val}")
                if read_val != 0.0: validation_passed_ocr += 1
        else: print("  - [OCR]    [SKIP] Window lost for validation.")

        print(f"Validation complete: {validation_passed_btn}/{len(buttons_on_this_screen)} buttons, {validation_passed_ocr}/{len(new_ocr_keys)} OCR.")
        if validation_passed_btn < len(buttons_on_this_screen) or validation_passed_ocr < len(new_ocr_keys):
            print("WARNING: Discovery inaccurate. Use Manual Fix modes.")
        print("="*50)
        return True

    # Catch specific API errors during discovery
    except google.api_core.exceptions.ResourceExhausted:
        print("ERROR: Discovery Failed - Quota Exceeded. Disabling."); GEMINI_OPERATIONAL = False; return False
    except google.api_core.exceptions.PermissionDenied:
        print("ERROR: Discovery Failed - Permission Denied. Disabling."); GEMINI_OPERATIONAL = False; return False
    except google.api_core.exceptions.DeadlineExceeded:
         print("ERROR: Discovery Failed - Timed Out."); return False
    except Exception as e:
        print(f"ERROR: Discovery failed. {e}"); traceback.print_exc(); return False

# Note: The 'bot_logic' module imports 'gemini_interface' to call these functions.
# Ensure 'bot_logic' does NOT import things that would cause a circle back to here.