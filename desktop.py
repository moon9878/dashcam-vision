"""Native desktop entry point (no browser or local web server)."""
from multiprocessing import freeze_support

if __name__ == "__main__":
    freeze_support()
    from dashcam_cv.desktop import main
    main()
