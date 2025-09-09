from src.realtime import run_realtime

if __name__ == "__main__":
    labels = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
    run_realtime("waste_model.h5", labels)
