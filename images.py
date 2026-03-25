import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np
tft=tf.config.experimental.list_physical_devices()
print(tft)
(x_train,y_train),(x_test,y_test)=tf.keras.datasets.cifar10.load_data()
print(x_train.shape)
print(x_train[0])
def plot_sample(index):
    plt.figure(figsize=(10,1))
    plt.imshow(x_train[index])
    plt.axis('off')
    plt.show()
#plot_sample(0)
classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']
print(classes[y_train[3][0]])
x_train_scaled=x_train / 255
x_test_scaled=x_test / 255
y_train = y_train.flatten()
y_test = y_test.flatten()
y_train_categorical = keras.utils.to_categorical(y_train, num_classes=10)
model=keras.Sequential([
    keras.layers.Flatten(input_shape=(32,32,3)),
    keras.layers.Dense(3000,activation='relu'),

    keras.layers.Dense(3000,activation='relu'),
    keras.layers.Dense(1000,activation='relu'),

    keras.layers.Dense(10,activation='sigmoid')

])
model.compile(optimizer='SGD',
              loss='catergorical_crossentropy',
              metrics=['accuracy']
              )
model.fit(x_train_scaled,y_train_categorical,epochs=25)