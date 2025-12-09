import os
from ultralytics import YOLO 

# --- CONFIGURATION ---
# Define paths and hyperparameters
DATA_CONFIG_PATH = 'FiveCrowns.yaml' 
BASE_MODEL = 'yolov8n.pt'  # Start with nano (fast) or switch to 'yolov8s.pt' (small, better accuracy)
NUM_EPOCHS = 400           # Increased epochs to give patience time to work
BATCH_SIZE = 16            # Number of images per batch (adjust based on your GPU memory)
PROJECT_NAME = 'Five_Crowns_Detector'
RUN_NAME = 'Five_Crowns_Detector_Run'
PATIENCE_EPOCHS = 50       # The number of epochs to wait for an improvement in val metrics before stopping.
DEGREES = 10.0
TRANSLATE = 0.3
SCALE= 0.9
SHEAR = 1.0
FLIPLR = 0.0

# ---------------------

def train_yolov8_model():
    """
    Initializes and trains the YOLOv8 model with early stopping.
    """
    print("--- Starting YOLOv8 Training ---")

    # 1. Initialize the YOLO model based on the chosen weights
    try:
        model = YOLO(BASE_MODEL)
    except Exception as e:
        print(f"Error initializing base model {BASE_MODEL}: {e}")
        print("Ensure 'ultralytics' is installed and your base model path is correct.")
        return

    # 2. Start training with the added 'patience' argument
    print(f"Training will stop if validation metrics do not improve for {PATIENCE_EPOCHS} epochs (Early Stopping enabled).")
    
    results = model.train(
        data=DATA_CONFIG_PATH,
        epochs=NUM_EPOCHS,
        batch=BATCH_SIZE,
        imgsz=640, # Input image size (standard for YOLO)
        project=PROJECT_NAME,
        name=RUN_NAME,
        #patience=PATIENCE_EPOCHS, # Early stopping parameter
        # Setting the base learning rate (optional, but can help with convergence)
        lr0=0.01,
        seed=42, # Ensure reproducibility and consistent data loading
        resume=False, # Force a fresh start and prevent loading corrupted weights
        scale=SCALE,
        shear=SHEAR,
        fliplr=FLIPLR
    )

    print("--- Training Complete ---")
    print(f"Results saved to: {os.path.join(PROJECT_NAME, RUN_NAME)}")
    print("The best model weights are located in the 'weights' subdirectory (best.pt).")

if __name__ == '__main__':
    train_yolov8_model()