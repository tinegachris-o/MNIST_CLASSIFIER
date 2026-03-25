import pandas as pd
import numpy as np
import tensorflow  as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split

#++++++++____
# LOAD DATA 
############
df=pd.read_csv("insurance.csv")
print("RUNNING...")
x_train,x_test,y_train,y_test=train_test_split(
df[['age','affordability']],
df['bought_insurance'],
test_size=0.2,
random_state=25


)
x_train_scale = x_train.copy()
x_train_scale['age'] = x_train_scale['age'] / 100

x_test_scale = x_test.copy()
x_test_scale['age'] = x_test_scale['age'] / 100

#================================
#HELPER FUNCTIONS
#================================
def sigmoid(x):
    return 1/(1+np.exp(-x))
def log_loss(y_true,y_predicted):
    epsilon=1e-15
    y_predicted = np.clip(y_predicted, epsilon, 1 - epsilon)
    return -np.mean(y_true * np.log(y_predicted) + (1 - y_true) * np.log(1 - y_predicted))
#===================================
# TENSOR FLOW
#===================================

tf_model=keras.Sequential([ keras.layers.Dense(
        1,
        input_shape=(2,),
        activation='sigmoid',
        kernel_initializer='ones',
        bias_initializer='zeros'
    )])
tf_model.compile(
optimizer=keras.optimizers.SGD(learning_rate=0.5),
loss='binary_crossentropy',
metrics=['accuracy']
)
tf_model.fit(x_train_scale,y_train,epochs=350,verbose=0)
tf_predictions=tf_model.predict(x_test_scale,verbose=0)

coef, intercept = tf_model.get_weights()
tf_w1 = coef[0][0]
tf_w2 = coef[1][0]
tf_bias = intercept[0]

print("TensorFlow results")
print("w1 =", tf_w1)
print("w2 =", tf_w2)
print("bias =", tf_bias)

# =========================
# FROM SCRATCH (FUNCTION VERSION)
# =========================
def gradient_descent(age,affordability,y_true,epochs,loss_th):
    w1=1
    w2=1
    bias=0
    rate=0.5
    n=len(age)

    age=np.array(age)
    affordability=np.array(affordability)
    y_true=np.array(y_true)
    age = np.array(age)
    affordability = np.array(affordability)
    y_true = np.array(y_true)

    for i in range(epochs):
        weighted_sum = w1 * age + w2 * affordability + bias
        y_predicted = sigmoid(weighted_sum)

        loss = log_loss(y_true, y_predicted)

        w1d = (1 / n) * np.dot(age, (y_predicted - y_true))
        w2d = (1 / n) * np.dot(affordability, (y_predicted - y_true))
        bias_d = np.mean(y_predicted - y_true)

        w1 = w1 - rate * w1d
        w2 = w2 - rate * w2d
        bias = bias - rate * bias_d

        if i % 50 == 0:
            print(f"[Scratch] Epoch {i}: w1={w1:.4f}, w2={w2:.4f}, bias={bias:.4f}, loss={loss:.4f}")

        if loss <= loss_th:
            break

    return w1, w2, bias


scratch_w1, scratch_w2, scratch_bias = gradient_descent(
    x_train_scale['age'],
    x_train_scale['affordability'],
    y_train,
    epochs=300,
    loss_th=0.3
)

print("\nGradient Descent from Scratch")
print("w1 =", scratch_w1)
print("w2 =", scratch_w2)
print("bias =", scratch_bias)


# =========================
# CLASS-BASED SCRATCH MODEL
# =========================
class myNN:
    def __init__(self):
        self.w1 = 1
        self.w2 = 1
        self.bias = 0

    def fit(self, age, affordability, y_true, epochs, loss_th):
        self.gradient_descent(age, affordability, y_true, epochs, loss_th)

    def gradient_descent(self, age, affordability, y_true, epochs, loss_th):
        rate = 0.5
        n = len(age)

        age = np.array(age)
        affordability = np.array(affordability)
        y_true = np.array(y_true)

        for i in range(epochs):
            weighted_sum = self.w1 * age + self.w2 * affordability + self.bias
            y_predicted = sigmoid(weighted_sum)

            loss = log_loss(y_true, y_predicted)

            w1d = (1 / n) * np.dot(age, (y_predicted - y_true))
            w2d = (1 / n) * np.dot(affordability, (y_predicted - y_true))
            bias_d = np.mean(y_predicted - y_true)

            self.w1 = self.w1 - rate * w1d
            self.w2 = self.w2 - rate * w2d
            self.bias = self.bias - rate * bias_d

            if i % 50 == 0:
                print(f"[Class] Epoch {i}: w1={self.w1:.4f}, w2={self.w2:.4f}, bias={self.bias:.4f}, loss={loss:.4f}")

            if loss <= loss_th:
                break

        return self.w1, self.w2, self.bias

    def predict(self, age, affordability):
        age = np.array(age) / 100
        affordability = np.array(affordability)
        weighted_sum = self.w1 * age + self.w2 * affordability + self.bias
        return sigmoid(weighted_sum)


my_model = myNN()

my_model.fit(
    x_train_scale['age'],
    x_train_scale['affordability'],
    y_train,
    epochs=300,
    loss_th=0.3
)

print("\nClass-based model results")
print("w1 =", my_model.w1)
print("w2 =", my_model.w2)
print("bias =", my_model.bias)


# =========================
# COMPARE WEIGHTS
# =========================
print("\n===== COMPARISON OF WEIGHTS =====")
print(f"TensorFlow w1:      {tf_w1:.4f}")
print(f"Scratch w1:         {scratch_w1:.4f}")
print(f"Class model w1:     {my_model.w1:.4f}")
print()

print(f"TensorFlow w2:      {tf_w2:.4f}")
print(f"Scratch w2:         {scratch_w2:.4f}")
print(f"Class model w2:     {my_model.w2:.4f}")
print()

print(f"TensorFlow bias:    {tf_bias:.4f}")
print(f"Scratch bias:       {scratch_bias:.4f}")
print(f"Class model bias:   {my_model.bias:.4f}")


# =========================
# COMPARE PREDICTIONS
# =========================
sample_age = 47
sample_affordability = 1

scratch_pred = sigmoid(scratch_w1 * (sample_age / 100) + scratch_w2 * sample_affordability + scratch_bias)
class_pred = my_model.predict([sample_age], [sample_affordability])[0]
tf_pred = tf_model.predict(np.array([[sample_age / 100, sample_affordability]]), verbose=0)[0][0]

print("\n===== PREDICTION COMPARISON =====")
print(f"Sample input -> age={sample_age}, affordability={sample_affordability}")
print("TensorFlow prediction: ", tf_pred)
print("Scratch prediction:    ", scratch_pred)
print("Class model prediction:", class_pred)
