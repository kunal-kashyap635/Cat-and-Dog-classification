# importing the necessary library
import numpy as np
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import tensorflow as tf
from keras import layers , models
from keras import preprocessing
import matplotlib.pyplot as plt

# importing the generator :- divided the data into patches and the small patch load in ram after the work is completed it automatically removed from the ram. example i have 10000 images so to work on complete 10000 images is difficult so we need help of generator.

train_ds = preprocessing.image_dataset_from_directory(
    directory = './petimages/train',
    labels='inferred',
    label_mode='int',
    image_size = (256,256),
    batch_size = 32,
)

validation_ds = preprocessing.image_dataset_from_directory(
    directory = './petimages/test',
    labels='inferred',
    label_mode='int',
    image_size = (256,256),
    batch_size = 32,
)

## normalize the data
def process(image,label):
    image = tf.cast(image/255,tf.float32)
    return image , label

train_ds = train_ds.map(process)
validation_ds = validation_ds.map(process)

## CNN model
model = models.Sequential()

conv_layer1 = layers.Conv2D(32,kernel_size=(3,3),padding='valid',activation='relu',input_shape=(256,256,3))
model.add(conv_layer1)

model.add(layers.BatchNormalization()) ## way of reducing overfitting

pool_layer1 = layers.MaxPooling2D(pool_size=(2,2),strides=2,padding='valid')
model.add(pool_layer1)

conv_layer2 = layers.Conv2D(64,kernel_size=(3,3),padding='valid',activation='relu')
model.add(conv_layer2)

model.add(layers.BatchNormalization())

pool_layer2 = layers.MaxPooling2D(pool_size=(2,2),strides=2,padding='valid')
model.add(pool_layer2)

conv_layer3 = layers.Conv2D(128,kernel_size=(3,3),padding='valid',activation='relu')
model.add(conv_layer3)

model.add(layers.BatchNormalization())

pool_layer3 = layers.MaxPooling2D(pool_size=(2,2),strides=2,padding='valid')
model.add(pool_layer3)

drop_layer = layers.Dropout(0.5)
model.add(drop_layer)

flat_layer = layers.Flatten()
model.add(flat_layer)

hidden_layer1 = layers.Dense(128,activation='relu')
model.add(hidden_layer1)

hidden_layer2 = layers.Dense(64,activation='relu')
model.add(hidden_layer2)

output_layer = layers.Dense(1,activation='sigmoid')
model.add(output_layer)

model.compile(loss='binary_crossentropy',optimizer='adam',metrics=['accuracy'])
model.summary()

history = model.fit(train_ds,epochs=10,validation_data=validation_ds,verbose=1)

val_loss, val_acc = model.evaluate(validation_ds)
print("val_loss ;- ",val_loss,"val_acc :- ",val_acc)

# graph ploting of training accuracy and validation accuracy(test accuracy)
plt.plot(history.history['accuracy'],color='red',label='train')
plt.plot(history.history['val_accuracy'],color='green',label='validation')
plt.legend()
plt.show()

# graph ploting of training loss and validation loss(test loss)
plt.plot(history.history['loss'],color='red',label='train')
plt.plot(history.history['val_loss'],color='green',label='validation')
plt.legend()
plt.show()

# save this model 
model.save("./catanddogclassification.h5")

# prediction on new image
import cv2

test_img = cv2.imread('./dog.jpg') ## read the image which are predicted
print(test_img)
print(test_img.shape)

test_img = cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB)  # OpenCV uses BGR by default

test_img = cv2.resize(test_img, (256,256))  # resize the image in 256x256 because our model is trained on 256x256

test_img = test_img / 255.0  ## normalize the image just like we done in the model

test_input = test_img.reshape(1,256,256,3) # give image to the model in batch form

prediction = model.predict(test_input)
print("Dog" if prediction > 0.5 else "Cat")