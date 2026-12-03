# Shared settings for the whole project.
# Change one value here and every script picks it up.
# PROJECT_NAME is left as a placeholder on purpose - Harsh is picking
# the final name (CovidLens / CoviRay-19 / CovScan-19) and it will be
# filled in everywhere at once after that.

PROJECT_NAME = "CovidLens"

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-4

# class order matters: index 0..3 everywhere (train, evaluate, app)
CLASSES = ["COVID-19", "Normal", "Pneumonia", "TB"]

# how the original dataset folders map onto our 4 classes.
# Lung Opacity is NOT TB, so it is left out on purpose.
SOURCE_TO_CLASS = {
    "COVID": "COVID-19",
    "Normal": "Normal",
    "Viral Pneumonia": "Pneumonia",
    "TUBERCULOSIS": "TB",
}

RANDOM_STATE = 42
TEST_SIZE = 0.10
VAL_SIZE = 0.10  # of what is left after the test split -> 80/10/10 overall
