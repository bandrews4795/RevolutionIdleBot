import pyautogui
import pygetwindow as gw # Keep for is_window_active check
import time
import random
import traceback
import numpy as np # Needed for image processing
import cv2 # Needed for image processing

# Import shared functions/variables from other modules
# --- v15.3: Corrected imports ---
# Import central elements from config_manager
from config_manager import (
    CONFIG, BOT_MEMORY, MEMORY_LOCK, save_bot_memory, load_memory, get_game_window,
    reload_config_file # Import the new reload function
)
# Import image recognition functions
from image_recognition import find_element_in_screenshot, warm_template_cache, TEMPLATE_CACHE
# Import OCR functions and flag
from ocr_reader import read_ocr_region, TESSERACT_AVAILABLE
# Import Gemini functions (import module to avoid cycles)
import gemini_interface

# --- v15.3 Bot Logic Module (Corrected Structure) ---

# --- Helper Functions ---
# get_game_window is now imported from config_manager

def is_window_active(window):
    """Checks if the game window is the foreground window."""
    if window is None or window.isMinimized: return False
    try:
        foreground_window = gw.getActiveWindow()
        # Check title match, allow partial match for robustness
        # Ensure titles are not None before comparing
        return foreground_window is not None and foreground_window.title and window.title and \
               (foreground_window.title == window.title or window.title in foreground_window.title)
    except Exception as e:
        # print(f"Debug: is_window_active error: {e}") # Optional debug
        return False # Safer default on errors (e.g., window closed suddenly)

def determine_current_screen_and_state(window):
    """
    Takes screenshot, identifies current screen based on config identifiers,
    and finds buttons relevant to that screen. Returns tuple:
    (screen_key_string, coords_dictionary, screenshot_pil_object | None)
    """
    if window is None or not all(hasattr(window, attr) for attr in ['left', 'top', 'width', 'height']):
        print("Error: Invalid game window object for state determination.")
        return "unknown", {}, None

    window_rect = (window.left, window.top, window.width, window.height)
    try:
        # Validate dimensions before screenshot
        if window_rect[2] <= 0 or window_rect[3] <= 0:
             print(f"Error: Invalid window dimensions for screenshot: {window_rect}")
             return "unknown", {}, None
        screenshot_pil = pyautogui.screenshot(region=window_rect)
        # Convert PIL Image to OpenCV format (BGR)
        screenshot_cv2 = cv2.cvtColor(np.array(screenshot_pil), cv2.COLOR_RGB2BGR)
    except Exception as e:
        print(f"Error taking or converting screenshot: {e}")
        traceback.print_exc()
        return "unknown", {}, None

    coords_dict = {}
    current_screen_key = "unknown"
    highest_confidence_found = -1 # For potentially ambiguous screens

    # Check for known screens by looking for their identifier images
    screens_config = CONFIG.get('screens', {})
    if not isinstance(screens_config, dict): # Ensure screens config is a dict
        print("Error: Invalid 'screens' section in config.")
        return "unknown", {}, screenshot_pil # Return unknown but provide screenshot

    # --- Screen Identification Logic ---
    identified_screen = None
    for screen_key, screen_data in screens_config.items():
        if screen_key.startswith("__") or not isinstance(screen_data, dict): continue # Skip comments/invalid entries
        identifier_key = screen_data.get('identifier_image', '').replace(".png", "")
        if not identifier_key:
            # print(f"Debug: Screen '{screen_key}' has no identifier_image defined.") # Optional debug
            continue

        # Check if template is loaded before trying to find
        if identifier_key not in TEMPLATE_CACHE or TEMPLATE_CACHE[identifier_key] is None:
            # print(f"Debug: Identifier '{identifier_key}' not in cache for screen '{screen_key}'.") # Optional debug
            continue

        local_coords = find_element_in_screenshot(screenshot_cv2, identifier_key)
        if local_coords:
            # Simple approach: First identifier found determines the screen.
            # Could be enhanced later if multiple identifiers might match.
            current_screen_key = screen_key
            # print(f"DEBUG: Identified screen as '{screen_key}' using '{identifier_key}'.") # Reduce noise
            break # Stop searching once a screen is identified

    # --- Button Finding Logic (only if screen identified) ---
    if current_screen_key != "unknown":
        buttons_to_find = screens_config[current_screen_key].get('buttons_on_screen', [])
        # Ensure buttons_to_find is a list
        if not isinstance(buttons_to_find, list):
            print(f"Warning: 'buttons_on_screen' for '{current_screen_key}' is not a list.")
            buttons_to_find = [] # Treat as empty

        # print(f"DEBUG: Searching for buttons on '{current_screen_key}': {buttons_to_find}") # Reduce noise
        for button_key in buttons_to_find:
            # Ensure button exists in global list before searching
            if button_key in CONFIG.get('all_buttons', {}):
                local_coords = find_element_in_screenshot(screenshot_cv2, button_key)
                # Convert local coords (relative to screenshot) to global screen coords
                coords_dict[button_key] = (window.left + local_coords[0], window.top + local_coords[1]) if local_coords else None
            else:
                # print(f"Debug: Button '{button_key}' listed for screen '{current_screen_key}' not found in 'all_buttons'.") # Optional debug noise
                coords_dict[button_key] = None # Mark as not found if not defined globally
    else:
        # If screen is unknown, still provide the screenshot for the Discovery Protocol
        print("DEBUG: Could not identify current screen based on configured identifiers.")
        pass # Fall through to return "unknown"

    return current_screen_key, coords_dict, screenshot_pil


def get_state_hash(screen_key, coords_dict):
    """Creates a unique string fingerprint for the current screen state."""
    fingerprint = []
    # Use buttons defined *for this screen* in the config to build the hash
    buttons_on_screen = CONFIG.get('screens', {}).get(screen_key, {}).get('buttons_on_screen', [])
    # Ensure it's iterable
    if not isinstance(buttons_on_screen, list): buttons_on_screen = []

    for key in sorted(buttons_on_screen):
        # Check if the button was found (coords exist and are not None)
        fingerprint.append(f"{key}:{bool(coords_dict.get(key))}") # Use .get for safety
    button_hash = "_".join(fingerprint)
    # Include screen key for uniqueness across screens
    return f"{screen_key}_{button_hash}"

def get_heuristic_action(screen_key, coords_dict):
    """Selects the highest priority available action based on config."""
    print("Using 'Dumb Brain' (Heuristic Fallback)...")
    # Get the priority list specific to the current screen, default to empty list
    priority_list = CONFIG.get('heuristic_priority', {}).get(screen_key, [])
    # Ensure it's iterable
    if not isinstance(priority_list, list): priority_list = []

    for button_key in priority_list:
        if button_key.startswith("__"): continue # Skip comments
        # Check if the button exists in the current coords_dict and is not None (i.e., visible)
        if coords_dict.get(button_key): # Use .get for safety
            print(f"Heuristic choice: '{button_key}'")
            return f"CLICK_{button_key.upper()}" # Convert key to action command
    print("Heuristic choice: No actions available.")
    return "WAIT" # Default if no priority actions are available

def execute_action(action_name, coords_dict):
    """Performs the specified action (click or wait)."""
    # Need click_at helper (defined locally for now)
    def click_at(coords, button_name="element"):
        if coords:
            # Add basic type check for coords
            if isinstance(coords, (tuple, list)) and len(coords) == 2:
                print(f"Action: Clicking '{button_name}' at {coords}")
                pyautogui.click(coords, duration=0.1)
            else:
                 print(f"Error: Invalid coordinates '{coords}' for click action '{button_name}'.")

    if action_name == "WAIT":
        print("Action: Waiting.")
        return

    key_to_click = action_name.replace("CLICK_", "").lower() # Convert action command to button key

    # Check if coords for this button were found in the current state
    button_coords = coords_dict.get(key_to_click) # Use .get for safety
    if button_coords is not None:
        click_at(button_coords, key_to_click)
    else:
        # --- Handle clicking navigation tabs that might not be part of the primary screen state ---
        nav_tabs = CONFIG.get('settings', {}).get('navigation_tabs', [])
        # Check if it's a known nav tab AND exists in the global button definitions
        if key_to_click in nav_tabs and key_to_click in CONFIG.get('all_buttons', {}):
             print(f"Attempting navigation click '{key_to_click}' (requires re-scan)...")
             window = get_game_window() # Re-get window in case it moved
             if window:
                  # Check window validity again
                  if not all(hasattr(window, attr) for attr in ['left', 'top', 'width', 'height']):
                      print(f"Warning: Invalid window object during nav click '{key_to_click}'.")
                      return
                  window_rect = (window.left, window.top, window.width, window.height)
                  try:
                      # Take a fresh screenshot just for this click
                      if window_rect[2] <= 0 or window_rect[3] <= 0: raise ValueError("Invalid rect")
                      screenshot_pil = pyautogui.screenshot(region=window_rect)
                      screenshot_cv2 = cv2.cvtColor(np.array(screenshot_pil), cv2.COLOR_RGB2BGR)
                      # Find the element *now*
                      local_coords = find_element_in_screenshot(screenshot_cv2, key_to_click) # From image_recognition
                      if local_coords:
                          global_coords = (window.left + local_coords[0], window.top + local_coords[1])
                          click_at(global_coords, key_to_click)
                          time.sleep(0.5) # Add small delay after tab clicks for screen transition
                          return # Click succeeded
                      else:
                          print(f"Warning: Could not re-find nav tab '{key_to_click}' during re-scan.")
                  except Exception as e: print(f"Error during nav click re-scan: {e}")
             else:
                  print(f"Warning: Could not get game window for nav click '{key_to_click}'.")
        else:
             # Action key is not in current coords and not a known nav tab
             print(f"Warning: Action '{action_name}' key '{key_to_click}' not visible or defined.")

# -----------------------------------------------------------------
# 5. BOT MAIN LOOP
# -----------------------------------------------------------------
def run_bot(memory_lock_from_main): # Accepts lock from main.py
    """Main execution loop for the bot."""
    # Use the passed lock for operations modifying shared state (BOT_MEMORY)

    print("Loading Bot Logic...")
    # warm_template_cache is called from main.py before this now

    print("\n" + "="*40)
    print(">>> Starting bot in 3 seconds <<<")
    print(">>> Click on the game window NOW and keep it focused <<<")
    print(">>> Move mouse to top-left corner to stop <<<")
    print("="*40)
    time.sleep(3)

    game_window = get_game_window() # From config_manager
    if not game_window: print("Bot exiting. Could not find game window."); return

    try:
        print(f"Attempting to control window: {game_window.title}")
        # Try activating once at start, but don't crash if it fails
        try: game_window.activate()
        except Exception: print("Note: Could not activate window, ensure it's focused.")
    except Exception as e: print(f"Warning: Issue with window object. {e}")

    load_memory() # From config_manager (uses internal lock)

    # Initialize RL variables
    last_currency = read_ocr_region(game_window, 'currency') if TESSERACT_AVAILABLE else 0
    last_time = time.time()
    screen_loop_counters = {} # Tracks loops per screen for re-discovery
    last_state_hash = None    # Tracks the previous state hash for stuck detection
    stuck_loop_count = 0      # Counts consecutive loops in the same state without currency change

    try:
        while True:
            # --- Get Current State ---
            game_window = get_game_window() # Re-get window object each loop
            if not game_window:
                 print("Game window lost. Stopping bot.")
                 break
            if not is_window_active(game_window):
                print("Game window is not active. Pausing..."); time.sleep(2); continue

            current_screen, coords, screenshot = determine_current_screen_and_state(game_window)

            if screenshot is None: # Handle case where screenshot failed
                 print("Error getting screenshot, pausing...")
                 time.sleep(5); continue

            action_to_take = "WAIT" # Default action if nothing else decided

            # --- Discovery ---
            if current_screen == "unknown":
                # *** FIX: Corrected function call (removed memory_lock) ***
                if not gemini_interface.handle_unknown_screen(screenshot, game_window):
                    print("Discovery failed. Pausing.")
                    time.sleep(10) # Wait before potentially retrying discovery
                
                # Reload config/cache *after* discovery attempt (success or fail)
                print("Reloading config and warming cache after discovery attempt...")
                # *** FIX: Use new reload_config_file() instead of full setup ***
                reload_config_file() 
                warm_template_cache() # Reload images based on potentially new config
                continue # Restart loop immediately to re-evaluate screen state

            # --- State Hashing & Stuck Timer ---
            state_hash = get_state_hash(current_screen, coords)
            current_currency_val = read_ocr_region(game_window, 'currency') if TESSERACT_AVAILABLE else 0

            # Update stuck counter only if RL is possible (currency reading works)
            if TESSERACT_AVAILABLE:
                currency_unchanged = abs(last_currency - current_currency_val) < 1e-9 # Tolerance
                if state_hash == last_state_hash and currency_unchanged:
                    stuck_loop_count += 1
                    print(f"Stuck count: {stuck_loop_count}/{CONFIG.get('settings',{}).get('stuck_timer_loops', 20)}")
                else:
                    stuck_loop_count = 0 # Reset if state or currency changed
                    last_state_hash = state_hash # Update last known state hash
            else: # If OCR isn't working, reset stuck counter and track state
                 stuck_loop_count = 0
                 last_state_hash = state_hash

            # --- Decision Making ---
            # Check Stuck Timer Activation
            stuck_threshold = CONFIG.get('settings', {}).get('stuck_timer_loops', 20)
            if TESSERACT_AVAILABLE and stuck_loop_count >= stuck_threshold:
                print("!! STUCK TIMER TRIGGERED !!")
                action_to_take = get_heuristic_action(current_screen, coords) # Try heuristic first
                if action_to_take == "WAIT": # If heuristic also suggests waiting
                    print("Stuck, no heuristic action. Trying navigation...")
                    nav_tabs = CONFIG.get('settings', {}).get('navigation_tabs', [])
                    # Find nav tabs that are currently *visible*
                    available_tabs = [tab for tab in nav_tabs if tab in coords and coords[tab] is not None]
                    if available_tabs:
                        nav_choice = random.choice(available_tabs)
                        action_to_take = f"CLICK_{nav_choice.upper()}"
                        print(f"Desperation move: Clicking random tab '{nav_choice}'")
                    else: print("Stuck, but no known navigation tabs seem available on this screen.")
                else: print(f"Taking heuristic action '{action_to_take}' to get unstuck.")
                stuck_loop_count = 0 # Reset timer after taking action

            # Normal Operation (Not Stuck or Stuck Timer Disabled)
            else:
                # Periodic Re-Discovery Check
                screen_loop_counters[current_screen] = screen_loop_counters.get(current_screen, 0) + 1
                rediscover_loops = CONFIG.get('settings', {}).get('rediscover_screen_every_n_loops', 1000)
                if screen_loop_counters[current_screen] >= rediscover_loops:
                    print(f"Loop limit ({rediscover_loops}) hit. Re-discovering screen '{current_screen}'...")
                    if game_window:
                         # *** FIX: Corrected function call (removed memory_lock) ***
                         gemini_interface.handle_unknown_screen(screenshot, game_window)
                    else: print("Lost window, can't re-discover.")
                    screen_loop_counters[current_screen] = 0 # Reset counter
                    
                    # Reload config/cache after attempt
                    print("Reloading config and warming cache after re-discovery attempt...")
                    # *** FIX: Use new reload_config_file() instead of full setup ***
                    reload_config_file()
                    warm_template_cache()
                    continue # Restart loop

                # Check Memory / Learn / Decide Action
                # Safely acquire lock ONLY when accessing/modifying BOT_MEMORY
                with memory_lock_from_main:
                    if state_hash not in BOT_MEMORY:
                        BOT_MEMORY[state_hash] = {} # Initialize if new state
                        # Start learning thread outside the lock if possible,
                        # but ensure BOT_MEMORY entry exists first
                        needs_advice = True
                    else:
                        needs_advice = False # State already exists

                if needs_advice:
                     # Call learning thread from gemini_interface
                     gemini_interface.get_gemini_advice_threaded(current_screen, state_hash, screenshot)

                # Determine available actions based on current visible buttons
                available_actions = [f"CLICK_{k.upper()}" for k,v in coords.items() if v is not None]
                if not available_actions: available_actions = ["WAIT"] # Always possible to wait

                # Exploration vs. Exploitation
                # Only explore if RL is possible (Tesseract works)
                if TESSERACT_AVAILABLE and random.random() < CONFIG.get('settings',{}).get('rl_exploration_rate', 0.15):
                    action_to_take = random.choice(available_actions)
                    print(f"Exploring: Chose random action '{action_to_take}'")
                else: # Exploit (or if RL disabled)
                    # Access memory safely using lock
                    with memory_lock_from_main:
                        state_memory = BOT_MEMORY.get(state_hash, {}) # Use .get for safety

                    if not state_memory: # If no memory yet, use heuristic
                        action_to_take = get_heuristic_action(current_screen, coords)
                    else: # Choose best known action based on reward
                        best_action, best_reward = "WAIT", -float('inf')
                        # Iterate outside lock, using a copy if necessary, though read-only is usually ok
                        for action, data in state_memory.items():
                            action_key = action.replace("CLICK_", "").lower()
                            # Check if the action corresponds to a button currently visible OR is WAIT
                            is_available = (action == "WAIT") or (action_key in coords and coords.get(action_key) is not None) # Use .get
                            current_reward = data.get('reward', -float('inf')) # Use .get
                            if current_reward > best_reward and is_available:
                                best_reward, best_action = current_reward, action
                        action_to_take = best_action
                    print(f"Exploiting: Chose best action '{action_to_take}'")

            # --- Execute Action & Calculate Reward ---
            execute_action(action_to_take, coords)

            if TESSERACT_AVAILABLE: # Only do reward calc if OCR works
                reward_wait = CONFIG.get('settings', {}).get('rl_reward_wait_seconds', 2.0)
                #print(f"Waiting {reward_wait}s to measure reward...") # Reduce noise
                time.sleep(reward_wait)

                # Re-get window in case it moved during wait
                current_game_window_for_reward = get_game_window() # From config_manager
                if not current_game_window_for_reward:
                    print("Lost game window during reward wait. Skipping reward.")
                    last_currency, last_time = 0, time.time() # Reset state for next valid loop
                    time.sleep(CONFIG.get('settings', {}).get('loop_delay_seconds', 1.0))
                    continue # Skip rest of loop

                current_currency = read_ocr_region(current_game_window_for_reward, 'currency')
                current_time = time.time()
                time_delta = current_time - last_time
                currency_delta = current_currency - last_currency

                # Learn from reward only if time has passed and action wasn't WAIT
                if time_delta > 0 and action_to_take != "WAIT":
                    reward = currency_delta / time_delta
                    # Filter out tiny rewards that are likely OCR noise
                    reward_threshold = 1e-9 # Adjust if needed
                    if abs(reward) > reward_threshold:
                        print(f"Reward: {reward:.2e} currency/sec")
                        # --- Safely update shared memory using lock ---
                        with memory_lock_from_main: # Use the passed lock
                            # Ensure state hash exists
                            if state_hash not in BOT_MEMORY: BOT_MEMORY[state_hash] = {}
                            # Ensure action exists for this state
                            if action_to_take not in BOT_MEMORY[state_hash]:
                                BOT_MEMORY[state_hash][action_to_take] = {"reward": 0.0, "count": 0, "source": "rl"}

                            old_data = BOT_MEMORY[state_hash][action_to_take]
                            old_reward = old_data.get('reward', 0.0)
                            old_count = old_data.get('count', 0)
                            # Overwrite Gemini's guess with first real data point
                            if old_data.get("source") == "gemini": old_reward, old_count = 0.0, 0

                            # Calculate moving average for the reward
                            # Avoid division by zero if count is somehow corrupted
                            new_count = old_count + 1
                            new_reward = ((old_reward * old_count) + reward) / new_count if new_count > 0 else reward


                            # Update the memory
                            BOT_MEMORY[state_hash][action_to_take]['reward'] = new_reward
                            BOT_MEMORY[state_hash][action_to_take]['count'] = new_count
                            BOT_MEMORY[state_hash][action_to_take]['source'] = "rl" # Mark as learned from RL
                            print(f"Learned: '{action_to_take}' reward -> {new_reward:.2e} (avg over {new_count})")
                    else: # Reward below noise threshold
                         # Only print noise if action wasn't WAIT
                         if action_to_take != "WAIT":
                              # print(f"Reward noise ({reward:.2e}), skipping learning for '{action_to_take}'.") # Reduce noise
                              pass # Just skip learning silently for noise

                else: # Time delta was zero or action was WAIT
                     if time_delta <= 0: print("Time delta zero, skipping reward calculation.")
                     # Don't print for WAIT action reward skip

                # Update time/currency *after* using them for reward calc for the next iteration
                last_currency = current_currency_val # Use currency value read at start of loop
                last_time = current_time # Use time when reward was measured

            else: # Tesseract not available
                # No RL, just wait the normal loop delay
                last_currency = current_currency_val # Still update currency if readable
                last_time = time.time() # Update time
                delay = CONFIG.get('settings', {}).get('loop_delay_seconds', 1.0)
                time.sleep(delay)

    except (KeyboardInterrupt, pyautogui.FailSafeException):
        print("\nBot stopped by user. Saving final memory...")
        save_bot_memory() # From config_manager (uses internal lock)
    except Exception as e:
        print(f"\nAn unexpected error occurred in main loop: {e}")
        traceback.print_exc();
        print("Attempting to save memory before exit...")
        save_bot_memory() # From config_manager (uses internal lock)