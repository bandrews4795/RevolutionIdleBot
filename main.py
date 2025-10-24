import sys
import traceback
import time

# --- Import Core Modules & Functions ---
try:
    # Import the central configuration and state management first
    import config_manager
    from config_manager import MEMORY_LOCK, CONFIG # Keep CONFIG here for the window check

    # Import other bot modules
    import ocr_reader
    import image_recognition
    import bot_logic
    import setup_wizards
    import gemini_interface # Import to check Gemini status

except ImportError as e:
    print(f"FATAL: Missing critical module. {e}")
    print("Please ensure all .py files (config_manager.py, ocr_reader.py, etc.) are in the same directory.")
    sys.exit(1)
except Exception as e:
    print(f"FATAL: An unexpected error occurred during import: {e}")
    traceback.print_exc()
    sys.exit(1)

def initial_startup_checks():
    """
    Runs all necessary startup checks and loads resources.
    Returns True on success, False on failure.
    """
    print("--- Initializing Bot ---")

    # 1. Load Config & Setup Gemini
    # This must be first as other modules depend on CONFIG
    print("Loading configuration and initializing Gemini...")
    if not config_manager.load_config_and_setup():
        print("CRITICAL: Failed to load or create configuration. Exiting.")
        return False
    
    # 2. Check Tesseract (for OCR)
    print("\nChecking for Tesseract-OCR...")
    ocr_reader.check_tesseract()
    if not ocr_reader.TESSERACT_AVAILABLE:
        print("WARNING: Tesseract-OCR not found or configured.")
        print("         Reinforcement Learning (RL) and OCR features will be disabled.")
    else:
        print("Tesseract-OCR check passed.")

    # 3. Warm Image Cache
    # This loads all images from /images defined in config.json
    print("\nWarming template cache (loading images)...")
    image_recognition.warm_template_cache()
    if not image_recognition.TEMPLATE_CACHE:
        print("WARNING: Template cache is empty. No images were loaded.")
        print("         If this is your first time, run Mode 1 (Discovery) or Mode 2 (Manual Capture).")
    else:
        print(f"Template cache loaded with {len(image_recognition.TEMPLATE_CACHE)} images.")
    
    # 4. Final Sanity Check
    print("\nVerifying game window...")
    window = config_manager.get_game_window()
    if not window:
        # Use the CONFIG we imported at the top for this check
        title = CONFIG.get('settings', {}).get('game_window_title', "Revolution Idle")
        print(f"WARNING: Game window '{title}' not found!")
        print("         Please ensure the game is running and the title matches in 'config.json'.")
    else:
        print(f"Game window '{window.title}' found successfully.")
    
    print("\n--- Startup Complete ---")
    return True

def main_menu():
    """Displays the main menu and handles user input."""
    
    print("\n" + "="*40)
    print("      Revolution Idle - Autonomous Bot")
    print("="*40)
    
    # *** FIX: Point to config_manager for the correct status ***
    # Display Gemini Status
    if config_manager.GEMINI_ENABLED:
        if config_manager.GEMINI_OPERATIONAL:
            print("  [ STATUS: 'Smart Brain' (Gemini) ENABLED ]")
        else:
            print("  [ STATUS: 'Smart Brain' (Gemini) FAILED - Check API Key/Quota ]")
    else:
        print("  [ STATUS: 'Smart Brain' (Gemini) DISABLED - No API Key ]")
        
    # Display Tesseract Status
    if ocr_reader.TESSERACT_AVAILABLE:
        print("  [ STATUS: 'RL Brain' (Tesseract) ENABLED ]")
    else:
        print("  [ STATUS: 'RL Brain' (Tesseract) DISABLED - OCR not found ]")
    
    print("\n--- Main Menu ---")
    print(" 1. Run Bot (Autonomous Mode)")
    print("    (Bot will start. Move mouse to top-left corner to stop.)")
    print("\n--- Setup & Fixes ---")
    print(" 2. Manual Button Capture (Fix/Add Button)")
    print(" 3. Manual OCR Calibration (Fix/Add Currency Reader)")
    print(" 4. Reload All Configs (After manual config.json edit)")
    print(" 5. Exit")

    while True:
        choice = input("\nEnter your choice (1-5): ").strip()
        if choice == '1':
            print("Starting Bot...")
            # Pass the global memory lock to the bot logic
            bot_logic.run_bot(config_manager.MEMORY_LOCK)
            break
        elif choice == '2':
            print("Starting Manual Button Capture Wizard...")
            # Pass the lock to the wizard so it can save config safely
            setup_wizards.run_manual_button_capture(config_manager.MEMORY_LOCK)
            print("Cache needs refresh after manual add...")
            image_recognition.warm_template_cache() # Refresh cache
            main_menu() # Return to menu
            break
        elif choice == '3':
            print("Starting Manual OCR Calibration Wizard...")
            # Pass the lock
            setup_wizards.run_ocr_calibration(config_manager.MEMORY_LOCK)
            main_menu() # Return to menu
            break
        elif choice == '4':
            print("Reloading all configurations...")
            if not initial_startup_checks():
                 print("Error during reload. Check messages above.")
            main_menu() # Return to menu
            break
        elif choice == '5':
            print("Exiting.")
            break
        else:
            print("Invalid choice. Please enter a number from 1 to 5.")

if __name__ == "__main__":
    try:
        if initial_startup_checks():
            main_menu()
        else:
            print("\nOne or more startup checks failed. Please resolve the issues above.")
            input("Press Enter to exit.")
    except Exception as e:
        print("\n" + "="*50)
        print("         A FATAL, UNHANDLED ERROR OCCURRED")
        print("="*50)
        traceback.print_exc()
        print("\nBot has crashed. Please review the error.")
        input("Press Enter to exit.")