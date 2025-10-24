import pytesseract
import cv2
import numpy as np
import re
import os
import pyautogui # Needed for screenshot
import traceback

# Import CONFIG from config_manager
# --- v15.3: Correct import ---
import config_manager

# --- v15.3 OCR Reader Module (Corrected Structure & Imports) ---

TESSERACT_AVAILABLE = False # Global flag, set by check_tesseract

def check_tesseract():
    """
    Checks for Tesseract installation using config path or defaults,
    and updates the global TESSERACT_AVAILABLE flag.
    Should be called once at startup after config is loaded.
    """
    global TESSERACT_AVAILABLE
    # Ensure config is loaded before trying to access settings
    if not CONFIG:
        print("Warning: CONFIG not loaded before Tesseract check.")
        TESSERACT_AVAILABLE = False
        return

    try:
        # 1. Check config for a specific path
        tesseract_path_config = CONFIG.get("settings", {}).get("tesseract_cmd_path")
        # 2. Check default Windows path
        default_win_path = r'C:\Program Files\Tesseract-OCR\tesseract.exe' # Common default

        cmd_path_to_use = None

        if tesseract_path_config and os.path.isfile(tesseract_path_config): # Check if config path is valid file
             cmd_path_to_use = tesseract_path_config
             print(f"Using Tesseract path from config: {cmd_path_to_use}")
        elif os.path.isfile(default_win_path):
             # Use default only if config path wasn't set or was invalid
             if not tesseract_path_config:
                 cmd_path_to_use = default_win_path
                 print(f"Using default Windows Tesseract path: {cmd_path_to_use}")
             else:
                 # Config path was set but invalid, rely on PATH
                 print(f"Warning: Tesseract path in config ('{tesseract_path_config}') not found. Relying on system PATH.")
        else:
             print("No specific Tesseract path found (config or default). Relying on system PATH.")

        # 3. Set the command path for pytesseract if a valid one was found
        if cmd_path_to_use:
             pytesseract.pytesseract.tesseract_cmd = cmd_path_to_use

        # 4. Try getting the version - this raises TesseractNotFoundError if it's still not found
        version = pytesseract.get_tesseract_version()
        print(f"Tesseract found (Version: {version}). RL features enabled.")
        TESSERACT_AVAILABLE = True

    except pytesseract.TesseractNotFoundError:
        print("Tesseract Error: Executable not found.")
        print("  Please install Tesseract-OCR and ensure it's in your system PATH,")
        tess_cmd_tried = cmd_path_to_use or "(System PATH)"
        print(f"  or set a valid 'tesseract_cmd_path' in config.json (tried: {tess_cmd_tried}).")
        TESSERACT_AVAILABLE = False
    except FileNotFoundError: # Catch if the explicitly set path is somehow invalid later
         print(f"Tesseract Error: The specified path '{pytesseract.pytesseract.tesseract_cmd}' was not found.")
         TESSERACT_AVAILABLE = False
    except Exception as e:
        print(f"Unexpected error during Tesseract check: {e}")
        traceback.print_exc()
        TESSERACT_AVAILABLE = False

def read_ocr_region(window, region_key):
    """Uses Tesseract to read text from a configured region."""
    global TESSERACT_AVAILABLE # Use the flag set by check_tesseract
    if not TESSERACT_AVAILABLE:
        # Only warn specifically about currency if Tesseract isn't working at all
        if region_key == 'currency': print("OCR Warning: Tesseract not available. RL disabled.")
        return 0.0 # Return 0.0 for calculations if OCR is off

    text = "" # Initialize text
    ocr_regions = CONFIG.get('ocr_regions', {})
    if region_key not in ocr_regions:
        print(f"Error: OCR region '{region_key}' not defined in config.")
        return 0.0

    try:
        r = ocr_regions[region_key]
        # Validate region data format more thoroughly
        if not isinstance(r, list) or len(r) != 4 or not all(isinstance(n, (int, float)) for n in r) or sum(r) <= 0: # Ensure sum > 0
             print(f"Error: OCR region '{region_key}' has invalid data {r} in config.")
             return 0.0

        # Ensure window object is valid before accessing attributes
        if window is None or not all(hasattr(window, attr) for attr in ['left', 'top', 'width', 'height']): # Check width/height too
            print(f"Error: Invalid game window object provided for reading OCR region '{region_key}'.")
            return 0.0

        # Calculate region relative to screen, using window coords
        # Ensure values are integers for pyautogui
        region_left = window.left + int(r[0])
        region_top = window.top + int(r[1])
        region_width = int(r[2])
        region_height = int(r[3])

        # Clamp region to screen bounds to prevent screenshot errors
        screen_width, screen_height = pyautogui.size()
        # Calculate clamped top-left
        clamped_left = max(0, region_left)
        clamped_top = max(0, region_top)
        # Calculate clamped width/height based on how much left/top was shifted
        # and ensuring it doesn't go off the right/bottom edge
        clamped_width = max(0, min(region_width - (clamped_left - region_left), screen_width - clamped_left))
        clamped_height = max(0, min(region_height - (clamped_top - region_top), screen_height - clamped_top))


        # Final check for valid dimensions after clamping
        if clamped_width <= 0 or clamped_height <=0:
             print(f"Error: OCR region '{region_key}' resulted in invalid dimensions [{clamped_left},{clamped_top},{clamped_width},{clamped_height}] after clamping.")
             return 0.0

        region_tuple = (clamped_left, clamped_top, clamped_width, clamped_height)

        # Take screenshot of the calculated region
        img_pil = pyautogui.screenshot(region=region_tuple)
        img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2GRAY)

        # Pre-processing steps for better OCR accuracy on typical game UIs
        # Apply thresholding (Otsu's method is good for auto-finding threshold)
        # Use adaptive thresholding if lighting varies, otherwise Otsu is fine
        img_thresh = cv2.threshold(img_cv, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        # Invert colors (Tesseract often prefers black text on white background)
        img_final = cv2.bitwise_not(img_thresh)
        # Optional: Add slight blur to reduce noise before thresholding if needed
        # img_final = cv2.medianBlur(img_final, 3) # Example: Median blur

        # Extract text using Tesseract
        # --psm 7: Assume a single uniform line of text.
        # Use --psm 6 if it might be a block of text.
        # Use --psm 13 for single line raw (Otsu + single line)
        # Experiment if default (psm 3) or psm 6/7/13 works better for your specific font/UI
        custom_config = r'--oem 3 --psm 7' # OEM 3 = Default engine, PSM 7 = single line
        try:
            text = pytesseract.image_to_string(img_final, config=custom_config)
        except pytesseract.TesseractError as e:
            # This can happen if Tesseract crashes
            print(f"Tesseract execution error for '{region_key}': {e}")
            return 0.0


        # --- Cleaning Logic ---
        # Remove common OCR misinterpretations
        text = text.replace('O', '0').replace('o', '0').replace('l', '1').replace('I', '1').replace('S', '5').replace('s', '5').replace('B', '8').replace(' ', '') # Remove spaces
        # Keep: digits, decimal point, 'e'/'E', '+' sign, '-' sign
        text = re.sub(r'[^\d.eE+\-]+', '', text)
        # If it's not scientific notation, be stricter
        if 'e' not in text.lower():
             text = re.sub(r'[^\d.\-]+', '', text)
        # Handle empty strings or just symbols after cleaning
        if not text or text in ['-', '+', '.']:
            # print(f"DEBUG OCR Clean: Text empty after clean for '{region_key}'") # Debug
            return 0.0

        # Convert cleaned text to float
        try:
            # Handle potential multiple decimal points or leading/trailing ones
            if text.count('.') > 1:
                parts = text.split('.', 1) # Split only on the first dot
                text = parts[0] + '.' + parts[1].replace('.', '') # Remove subsequent dots
            text = text.strip('.') # Remove leading/trailing dots

            # Handle potential multiple 'e's or signs (less common but possible)
            if 'e' in text.lower():
                 parts = re.split(r'[eE]', text, 1)
                 base = parts[0]
                 exponent = parts[1].replace('+', '').replace('-', '') # Keep only one sign
                 sign = "-" if "-" in parts[1] else ""
                 text = f"{base}e{sign}{exponent}"

            if not text or text in ['-', '+', '.']: return 0.0 # Re-check after complex cleaning

            return float(text)
        except ValueError:
            print(f"OCR Warning: Could not convert cleaned text '{text}' to float for region '{region_key}'.")
            return 0.0 # Return 0 if conversion fails

    except pytesseract.TesseractNotFoundError:
        # This might happen if Tesseract becomes unavailable mid-run
        print("CRITICAL OCR Error: Tesseract executable became unavailable.")
        TESSERACT_AVAILABLE = False # Disable further attempts
        return 0.0
    except Exception as e:
        print(f"Unexpected OCR Error reading '{region_key}': {e}. Raw text: '{text}'.")
        traceback.print_exc() # Print full traceback for unexpected errors
        return 0.0