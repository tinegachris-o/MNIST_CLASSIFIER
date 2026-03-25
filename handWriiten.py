import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
(x_train,y_train),(x_test,y_test)=keras.datasets.mnist.load_data()
print(len(x_train))
print(len(x_test))
plt.matshow(x_train[0])
#plt.show()
"""x_train_flattened=x_train.reshape(len(x_train),28*28)/255
x_test_flattened=x_test.reshape(len(x_test),28*28)/255"""
x_train = x_train / 255.0
x_test = x_test / 255.0
model=keras.Sequential([
    keras.layers.Flatten(input_shape=(28,28)),
    keras.layers.Dense(100,activation="relu"),
    keras.layers.Dense(10,activation="softmax")
])

model.compile(
    optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy']
            )


model.fit(x_train,y_train,epochs=5)
y_predicted=model.predict(x_test)
"""for i in range(3):
    plt.matshow(x_test[i])
    plt.title(f"Predicted:{np.argmax(y_predicted[i])} | Actual: {y_test[i]}")
    plt.show()
"""
y_predicted_labels=[np.argmax(i) for i in y_predicted]
y_predicted_labels[:5]

#cm=tf.math.confusion_matrix(labels=y_test,predictions=y_predicted_labels)
cm = tf.math.confusion_matrix(labels=y_test, predictions=y_predicted_labels).numpy()
model.evaluate(x_test,y_test)
plt.figure(figsize=(10,7))
sns.heatmap(cm,annot=True)
plt.xlabel('Predicted')
plt.ylabel('Truth')
plt.show()