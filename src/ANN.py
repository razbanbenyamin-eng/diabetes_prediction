from keras.models import Sequential
from keras.layers import Dense
import tensorflow as tf

def MLP():

    model = Sequential([
        Dense(16,activation='relu',input_dim = 8),
        Dense(32,activation='relu'),
        Dense(1,activation='sigmoid')
    ])
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model