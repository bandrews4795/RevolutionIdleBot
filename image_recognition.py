import cv2
import numpy as np
import os
import traceback

# Import CONFIG from config_manager to access shared configuration
# --- v15.3: Correct import ---
# *** FIX: Import CONFIG_FILE as well ***
from config_manager import CONFIG, CONFIG_FILE

# --- v15.3 Image Recognition Module (Corrected Structure) ---

# Global cache for loaded templates
TEMPLATE_CACHE = {} # Defined HERE

def warm_template_cache():
    """Loads all button images defined in the config into memory."""
    global TEMPLATE_CACHE # Allow modification of the global cache defined in this module
    print("Warming up template cache...")
    TEMPLATE_CACHE = {} # Clear previous cache

    # Safely access settings and image folder from CONFIG
    # Ensure CONFIG is populated before accessing
    if not CONFIG:
        print("  - ERROR: CONFIG not loaded. Cannot warm template cache.")
        return

    settings = CONFIG.get('settings', {})
    image_folder = settings.get('image_folder', 'images')

    if not os.path.isdir(image_folder):
        print(f"  - WARNING: Image folder '{image_folder}' not found. Cannot load templates.")
        os.makedirs(image_folder, exist_ok=True) # Attempt to create folder
        print(f"  - Created image folder: '{image_folder}'")
        # return # Continue even if folder was just created

    buttons_to_load = CONFIG.get('all_buttons', {})
    has_buttons = any(not k.startswith("__") for k in buttons_to_load)

    if not has_buttons:
         # *** FIX: Use imported CONFIG_FILE variable ***
         config_file_name = CONFIG_FILE
         print(f"  - NOTE: No buttons defined in '{config_file_name}'. Cache empty.")
         print("      (Run Bot Mode 1 for Discovery or Mode 2 for Manual Capture)")
         return

    loaded_count = 0
    error_count = 0
    missing_count = 0
    for key, data in buttons_to_load.items():
        if key.startswith("__"): continue # Skip comments

        if not isinstance(data, dict):
            print(f"  - WARNING: Invalid config format for button '{key}'.")
            error_count += 1; continue
        image_name = data.get('image')
        if not image_name:
             print(f"  - WARNING: Missing 'image' name for button '{key}'.")
             error_count += 1; continue

        template_path = os.path.join(image_folder, image_name)
        if not os.path.exists(template_path):
            print(f"  - WARNING: Image file not found for '{key}': {template_path}")
            TEMPLATE_CACHE[key] = None
            missing_count += 1
        else:
            try:
                template_img = cv2.imread(template_path, cv2.IMREAD_COLOR)
                if template_img is not None:
                    TEMPLATE_CACHE[key] = template_img
                    loaded_count += 1
                else:
                    print(f"  - ERROR: OpenCV failed to load image for '{key}' (corrupted?). Path: {template_path}")
                    TEMPLATE_CACHE[key] = None
                    error_count += 1
            except Exception as e:
                print(f"  - ERROR: Exception loading image for '{key}': {e}")
                traceback.print_exc()
                TEMPLATE_CACHE[key] = None
                error_count += 1
    print(f"Template cache warming complete. Loaded: {loaded_count}, Missing: {missing_count}, Errors: {error_count}")


def find_element_in_screenshot(screenshot_cv2, button_key):
    """
    Scans a given OpenCV screenshot image for a pre-loaded template image.

    Args:
        screenshot_cv2: The OpenCV image (BGR format) of the screen region.
        button_key: The key (string) corresponding to the button in the config and TEMPLATE_CACHE.

    Returns:
        A tuple (center_x, center_y) of the button's center coordinates
        relative to the screenshot's top-left corner if found, otherwise None.
    """
    global TEMPLATE_CACHE # Access global cache

    template_cv2 = TEMPLATE_CACHE.get(button_key)

    # --- Input Validation ---
    if template_cv2 is None:
        # Don't warn every time, expected if image missing/failed load
        return None
    if not hasattr(template_cv2, 'shape') or len(template_cv2.shape) < 2:
         # print(f"Warning: Invalid template '{button_key}'.") # Debug noise
         return None
    if screenshot_cv2 is None or not hasattr(screenshot_cv2, 'shape') or len(screenshot_cv2.shape) < 2:
         # print(f"Warning: Invalid screenshot for '{button_key}'.") # Debug noise
         return None

    # --- Size Check ---
    try:
        t_h, t_w = template_cv2.shape[:2]
        s_h, s_w = screenshot_cv2.shape[:2]
    except AttributeError:
        print(f"Error accessing shape for template '{button_key}' or screenshot.")
        return None # Avoid crash if shape attribute missing unexpectedly

    if t_h > s_h or t_w > s_w:
        # print(f"Debug: Template '{button_key}' ({t_w}x{t_h}) > screenshot ({s_w}x{s_h})") # Debug
        return None

    # --- Template Matching ---
    try:
        result = cv2.matchTemplate(screenshot_cv2, template_cv2, cv2.TM_CCOEFF_NORMED)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
    except cv2.error as e:
        print(f"OpenCV Error during matchTemplate for '{button_key}': {e}")
        return None
    except Exception as e:
        print(f"Unexpected error during template matching for '{button_key}': {e}")
        traceback.print_exc()
        return None

    # --- Confidence Check ---
    # Safely access confidence value from CONFIG, provide default
    confidence = CONFIG.get('all_buttons', {}).get(button_key, {}).get('confidence', 0.85)
    # Ensure confidence is a float between 0 and 1
    try:
        confidence = float(confidence)
        if not (0.0 <= confidence <= 1.0):
             print(f"Warning: Invalid confidence '{confidence}' for '{button_key}', using 0.85.")
             confidence = 0.85
    except ValueError:
         print(f"Warning: Non-numeric confidence '{confidence}' for '{button_key}', using 0.85.")
         confidence = 0.85


    if max_val >= confidence:
        top_left_x, top_left_y = max_loc
        center_x = top_left_x + (t_w // 2)
        center_y = top_left_y + (t_h // 2)
        # print(f"Found '{button_key}' at ({center_x},{center_y}) relative with conf {max_val:.2f}") # Debug
        return (center_x, center_y)
    else:
        # print(f"'{button_key}' not found (Max conf: {max_val:.2f} < {confidence})") # Debug noise
        return None