import os
from keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from keras.callbacks import EarlyStopping, ModelCheckpoint

# Base dataset directory (absolute path)
# NOTE: The path was updated to be more consistent. Please verify this path
# exists on your system and points to the 'HandGestureDataset' folder.
# You can use forward slashes for cross-platform compatibility.
base_dir = "C:/Users/Pratham/OneDrive/Artificial intelligence project/Hand Gesture recognition/Dataset"

# Verify that the base directory exists before proceeding.
if not os.path.exists(base_dir):
    print(f"Error: The base directory '{base_dir}' was not found.")
    print("Please check the path and make sure it is correct.")
    exit()

# Build CNN Model
model = Sequential()
model.add(Input(shape=(256, 256, 1)))  # Use Input() instead of input_shape to avoid warnings
model.add(Conv2D(32, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(128, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(256, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Flatten())
model.add(Dense(units=150, activation='relu'))
model.add(Dropout(0.25))

model.add(Dense(units=6, activation='softmax'))

# Compile the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# Image augmentation and preprocessing
train_datagen = ImageDataGenerator(
    rescale=1.0/255,
    rotation_range=15,
    shear_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.15,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1.0/255)

# Train Set
train_path = os.path.join(base_dir, "train")

# Check if the train path exists
if not os.path.exists(train_path):
    print(f"Error: The training directory '{train_path}' was not found.")
    print("Please check your folder structure inside HandGestureDataset.")
    exit()

training_set = train_datagen.flow_from_directory(
    train_path,
    target_size=(256, 256),
    color_mode='grayscale',
    batch_size=8,
    class_mode='categorical'
)

# Validation Set
val_path = os.path.join(base_dir, "test")

# Check if the test path exists
if not os.path.exists(val_path):
    print(f"Error: The validation directory '{val_path}' was not found.")
    print("Please check your folder structure inside HandGestureDataset.")
    exit()

val_set = val_datagen.flow_from_directory(
    val_path,
    target_size=(256, 256),
    color_mode='grayscale',
    batch_size=8,
    class_mode='categorical'
)

# Debug: Print number of images found
print("\n✅ Images in training set:")
for cls, idx in training_set.class_indices.items():
    cls_path = os.path.join(train_path, cls)
    if os.path.exists(cls_path):
        print(f"  {cls}: {len(os.listdir(cls_path))} images")
    else:
        print(f"  Warning: Directory for class '{cls}' not found at '{cls_path}'")

print("\n✅ Images in validation set:")
for cls, idx in val_set.class_indices.items():
    cls_path = os.path.join(val_path, cls)
    if os.path.exists(cls_path):
        print(f"  {cls}: {len(os.listdir(cls_path))} images")
    else:
        print(f"  Warning: Directory for class '{cls}' not found at '{cls_path}'")


# Callbacks
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    'model.keras',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max'
)

# Train the model
model.fit(
    training_set,
    steps_per_epoch=len(training_set),
    epochs=50,
    validation_data=val_set,
    validation_steps=len(val_set),
    callbacks=[early_stopping, checkpoint]
)
