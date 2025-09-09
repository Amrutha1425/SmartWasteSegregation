import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from src.model import build_model

def train_model(data_dir, num_classes, epochs=10):
    datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
    train_gen = datagen.flow_from_directory(data_dir, target_size=(224,224), batch_size=32, subset='training')
    val_gen = datagen.flow_from_directory(data_dir, target_size=(224,224), batch_size=32, subset='validation')

    model = build_model(num_classes)
    history = model.fit(train_gen, validation_data=val_gen, epochs=epochs)
    model.save("waste_model.h5")
    return history
