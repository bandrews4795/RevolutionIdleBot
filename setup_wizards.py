import pyautogui
import time
import os
import json # Needed for saving config
import pygetwindow as gw # Keep for window functions if needed locally (though get_window is central)
import traceback

# Import shared config, save function, and get_window function
# --- v15.3: Corrected imports ---
from config_manager import CONFIG, save_config_file, get_game_window
# --- v15.3: No need to import MEMORY_LOCK, it's passed as argument ---

# Need ocr_reader for validation test
from ocr_reader import read_ocr_region, TESSERACT_AVAILABLE, check_tesseract

# --- v15.3 Manual Setup Wizards (Corrected Imports & Structure) ---

# --- Helper to get window uses the imported function ---
# def _get_game_window_local(): # No longer needed

def run_manual_button_capture(memory_lock): # Accepts lock from main.py
    """A simple tool to add/fix one-off buttons."""
    print("--- Manual Button Capture (Advanced) ---")
    print("Use this to fix a button that Discovery Protocol got wrong,")
    print("or to add buttons Discovery might have missed.")

    window = get_game_window() # Use the function from config_manager
    if not window: print("Game window not found. Please ensure game is running."); return
    try:
        window.activate()
        print("Game window activated.")
    except Exception as e:
        print(f"Warning: Could not activate game window: {e}")
        time.sleep(1) # Give a moment in case focus shifts back

    button_key = input("Enter unique key for button (e.g., 'upgrade_1', 'close_popup'): ").strip().lower().replace(" ", "_")
    if not button_key: print("Cancelled."); return
    if button_key.startswith("__"): print("Keys cannot start with '__'."); return

    # Check if button exists and inform user
    existing_button_data = CONFIG.get('all_buttons', {}).get(button_key)
    if existing_button_data:
        print(f"Button '{button_key}' already exists. Overwriting its image and settings.")
        # Pre-fill defaults from existing data
        default_w = existing_button_data.get('capture_width', 100)
        default_h = existing_button_data.get('capture_height', 50)
        default_conf = existing_button_data.get('confidence', 0.85)
    else:
        print(f"Adding new button '{button_key}'.")
        default_w, default_h, default_conf = 100, 50, 0.85

    img_name = f"{button_key}.png" # Standard naming convention

    try:
        # Get dimensions and confidence with defaults
        w_input = input(f"  > Width for '{button_key}' (pixels) [Enter={default_w}]: ")
        w = int(w_input) if w_input else default_w
        h_input = input(f"  > Height for '{button_key}' (pixels) [Enter={default_h}]: ")
        h = int(h_input) if h_input else default_h
        conf_input = input(f"  > Confidence (0.1-1.0) [Enter={default_conf:.2f}]: ")
        conf = float(conf_input) if conf_input else default_conf

        # Validate inputs
        if not (0.1 <= conf <= 1.0): raise ValueError("Confidence must be between 0.1 and 1.0")
        if w <= 0 or h <= 0: raise ValueError("Width and Height must be positive.")
    except ValueError as e:
        print(f"Invalid input: {e}. Please enter valid numbers."); return

    button_data = {"image": img_name, "capture_width": w, "capture_height": h, "confidence": conf}

    # Prepare image folder
    image_folder = CONFIG.get('settings', {}).get('image_folder', 'images')
    try:
        os.makedirs(image_folder, exist_ok=True)
    except Exception as e:
        print(f"ERROR: Could not create image folder '{image_folder}': {e}"); return

    # Capture sequence
    print(f"\n>>> Move mouse cursor to the CENTER of the '{button_key}' button <<<")
    for i in range(5, 0, -1): print(f"Capturing in {i}..."); time.sleep(1)

    try:
        pos = pyautogui.position()
        screen_w, screen_h = pyautogui.size()

        # Calculate capture region (top-left coords + width/height)
        left = max(0, pos.x - (w // 2))
        top = max(0, pos.y - (h // 2))
        # Clamp width/height based on screen edges
        capture_w = min(w, screen_w - left)
        capture_h = min(h, screen_h - top)

        if capture_w <= 0 or capture_h <= 0:
             print("ERROR: Calculated capture region has invalid size (mouse too close to edge?)."); return

        region = (left, top, capture_w, capture_h)
        img = pyautogui.screenshot(region=region)
        save_path = os.path.join(image_folder, button_data['image'])
        img.save(save_path)
        print(f"SUCCESS: Saved '{button_key}' image to '{save_path}'")

        # --- Safely update shared CONFIG using the passed lock ---
        with memory_lock:
            if 'all_buttons' not in CONFIG: CONFIG['all_buttons'] = {}
            CONFIG['all_buttons'][button_key] = button_data
            save_config_file() # Use save function from config_manager (handles lock)

        # --- Add button to a screen (optional) ---
        print("\nAvailable screens:", list(s for s in CONFIG.get('screens', {}) if not s.startswith("__")))
        screen_key = input("Enter screen key to add this button to (or press Enter to skip): ").strip()
        if screen_key:
             with memory_lock: # Need lock to modify CONFIG
                 screens = CONFIG.get('screens', {}) # Get latest CONFIG state
                 if screen_key in screens:
                     # Ensure 'buttons_on_screen' exists and is a list
                     if not isinstance(screens[screen_key].get('buttons_on_screen'), list):
                         screens[screen_key]['buttons_on_screen'] = []

                     if button_key not in screens[screen_key]['buttons_on_screen']:
                         screens[screen_key]['buttons_on_screen'].append(button_key)
                         print(f"Added '{button_key}' to screen '{screen_key}'")
                         save_config_file() # Save the change
                     else:
                         print(f"Button '{button_key}' is already listed on screen '{screen_key}'.")
                 else:
                     print(f"Warning: Screen '{screen_key}' not found in config. Button not added to screen.")

        # --- Invalidate image cache after adding/updating ---
        # Need image_recognition module for this
        try:
             from image_recognition import warm_template_cache
             print("Refreshing image cache...")
             warm_template_cache()
        except ImportError:
             print("Warning: Could not refresh image cache (import error).")
        except Exception as e:
             print(f"Warning: Error refreshing image cache: {e}")


    except Exception as e:
        print(f"ERROR during capture or saving: {e}")
        traceback.print_exc()

def run_ocr_calibration(memory_lock): # Accepts lock from main.py
    """Guided wizard to find and save coordinates for an OCR region."""
    print("--- Guided OCR Calibration ---")
    print("This helps the bot read text like 'currency' for the RL loop.")

    window = get_game_window() # Use the function from config_manager
    if not window: print("Game window not found."); return
    try: window.activate(); print("Game window activated.")
    except Exception: print("Could not activate window.")

    key_to_calibrate = input("Enter unique key for OCR region (e.g., 'currency', 'level'): ").strip().lower().replace(" ", "_")
    if not key_to_calibrate: print("Cancelled."); return
    if key_to_calibrate.startswith("__"): print("Keys cannot start with '__'."); return

    print(f"\nStep 1: Move mouse to TOP-LEFT corner of the '{key_to_calibrate}' text.")
    print("        (Position cursor just before/above the first character)")
    for i in range(5, 0, -1): print(f"Reading in {i}..."); time.sleep(1)
    pos1 = pyautogui.position(); print(f"Got top-left: {pos1}")

    print(f"\nStep 2: Move mouse to BOTTOM-RIGHT corner of the '{key_to_calibrate}' text.")
    print("        (Position cursor just after/below the last character)")
    for i in range(5, 0, -1): print(f"Reading in {i}..."); time.sleep(1)
    pos2 = pyautogui.position(); print(f"Got bottom-right: {pos2}")

    # Convert global screen coords to window-relative coords [x, y, w, h]
    # Add safety checks for window attributes
    if not all(hasattr(window, attr) for attr in ['left', 'top']):
        print("ERROR: Could not get valid window coordinates."); return
    x = pos1.x - window.left
    y = pos1.y - window.top
    w = pos2.x - pos1.x
    h = pos2.y - pos1.y
    if w <= 0 or h <= 0: print("ERROR: Invalid coordinates (Width/Height <= 0). Top-left must be above and left of bottom-right."); return

    # Ensure coords are non-negative relative to window
    x = max(0, x)
    y = max(0, y)

    region_array = [x, y, w, h] # Stored as [relative_x, relative_y, width, height]

    # --- Safely update shared CONFIG using the passed lock ---
    with memory_lock:
        if 'ocr_regions' not in CONFIG: CONFIG['ocr_regions'] = {}
        CONFIG['ocr_regions'][key_to_calibrate] = region_array
        save_config_file() # Use save function from config_manager (handles lock)
    print(f"SUCCESS: Saved '{key_to_calibrate}' region {region_array} to config.")

    print("\nRunning validation test..."); time.sleep(1) # Short pause for focus
    try:
        # Need window object again for reading
        current_window = get_game_window() # Re-get window
        if current_window:
             # Ensure Tesseract check has run if not already done via main startup
             # check_tesseract is called in main.py, TESSERACT_AVAILABLE should be set
             if TESSERACT_AVAILABLE:
                 read_val = read_ocr_region(current_window, key_to_calibrate)
                 print("="*30 + f"\n  Test Read: {read_val}\n" + "="*30)
                 print("  (If this looks wrong [e.g., 0.0 or gibberish], try calibration again)")
                 print("  (Ensure mouse positions accurately box ONLY the text)")
             else:
                 print("Validation skipped: Tesseract not available.")
        else:
             print("Could not get window for validation read.")
    except Exception as e:
        print(f"Test read failed: {e}")
        traceback.print_exc()

# Note: check_tesseract is imported from ocr_reader but called from main.py