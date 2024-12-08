# import required packages
from silence_tensorflow import silence_tensorflow
silence_tensorflow()
import cv2
from tensorflow.python.keras.models import Sequential, load_model
from tensorflow.python.keras.layers import Dense,AveragePooling2D,ZeroPadding2D, Conv2D, MaxPooling2D, Dropout, Flatten
from tensorflow.python.keras.optimizers import adam_v2
#from tensorflow.python.keras.optimizers import Adam
from keras.src.legacy.preprocessing.image import ImageDataGenerator
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1' 
import tensorflow.python.keras as tf_keras
from keras import __version__
tf_keras.__version__ = __version__

import tensorflow as tf

from sklearn.datasets import make_circles
from matplotlib import pyplot
from sklearn import metrics 
from sklearn.metrics import confusion_matrix, classification_report,ConfusionMatrixDisplay
import numpy as np
from tensorflow.python.keras.callbacks import ReduceLROnPlateau, EarlyStopping  
from tensorflow.python.keras.regularizers import l2 

# Initialize image data generator with rescaling
train_data_gen = ImageDataGenerator(
    rescale=1./255,  
    rotation_range=10,  
    width_shift_range=0.1,  
    height_shift_range=0.1,  
    shear_range=0.2,  
    zoom_range=.1,  
    horizontal_flip=True,  
    fill_mode='nearest', 
    featurewise_center=False,
    featurewise_std_normalization=False)
validation_data_gen = ImageDataGenerator(rescale=1./255)

# Preprocess all test images
train_generator = train_data_gen.flow_from_directory(
        'data/train',
        target_size=(48, 48),
        batch_size=64,
        color_mode="grayscale",
        class_mode='categorical')

# Preprocess all train images
validation_generator = validation_data_gen.flow_from_directory(
        'data/test',
        target_size=(48, 48),
        batch_size=64,
        color_mode="grayscale",
        class_mode='categorical')

X, y = make_circles(n_samples=1000, noise=0.1, random_state=1)
# split into train and test
n_test = 50
trainX, testX = X[:n_test, :], X[n_test:, :]
trainy, testy = y[:n_test], y[n_test:]




# create model structure
emotion_model = Sequential()

emotion_model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(48, 48, 1)))
emotion_model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
emotion_model.add(MaxPooling2D(pool_size=(2, 2)))
emotion_model.add(Dropout(0.15))
emotion_model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
emotion_model.add(MaxPooling2D(pool_size=(2, 2)))
emotion_model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
emotion_model.add(MaxPooling2D(pool_size=(2, 2)))
emotion_model.add(Dropout(0.15))
emotion_model.add(Flatten())
emotion_model.add(Dense(1024, activation='relu'))
emotion_model.add(Dropout(0.25))
emotion_model.add(Dense(7, activation='softmax'))
cv2.ocl.setUseOpenCL(False)
emotion_model.compile(loss='categorical_crossentropy', optimizer=adam_v2.Adam(learning_rate=0.0001, decay=1e-6), metrics=['accuracy'])
print(emotion_model.summary())



#emotion_model.compile(loss='mse', optimizer=adam_v2.Adam(learning_rate=0.0001, decay=1e-6), metrics=['accuracy','mse','mae', 'mape'])


#reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=5, min_lr=0.00001)  
#early_stopping = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)  

# Train the neural network/model

history = emotion_model.fit(
    train_generator,
    steps_per_epoch=28709 // 64,
    epochs=50,
    validation_data=validation_generator,
    validation_steps=7178 // 64,
    #validation_steps=validation_generator.samples // validation_generator.batch_size, 
    #callbacks=[reduce_lr, early_stopping]  
)

# save model structure in jason file
model_json = emotion_model.to_json()
with open("emotion_model.json", "w") as json_file:
    json_file.write(model_json)

# save trained model weight in .h5 file
emotion_model.save_weights('emotion_model.h5')

# Generate predictions on the validation data  
validation_generator.reset()  # Reset the generator to the start  
predictions = emotion_model.predict(validation_generator, steps=validation_generator.samples // validation_generator.batch_size + 1)  
predicted_classes = np.argmax(predictions, axis=1)  

# Obtain the true classes from the generator  
true_classes = validation_generator.classes  
class_labels = list(validation_generator.class_indices.keys())  # Getting the class labels  

# Compute confusion matrix  
conf_matrix = confusion_matrix(true_classes, predicted_classes)  

# Display the confusion matrix  
disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=class_labels)  
disp.plot(cmap="Blues")  
pyplot.title('Confusion Matrix')  
pyplot.show() 

#pyplot.title('mse')
#pyplot.plot(history.history['mse'],label='mse')
#pyplot.show()
#pyplot.title('mae')
#pyplot.plot(history.history['mae'],label='mae')
#pyplot.show()
#pyplot.title('mape')
#pyplot.plot(history.history['mape'],label='mape')
#pyplot.show()
pyplot.subplot(211)
pyplot.title('Loss')
pyplot.ylabel('Loss')
pyplot.xlabel('Epoch')
pyplot.plot(history.history['loss'], label='train')
pyplot.plot(history.history['val_loss'], label='test')
pyplot.legend()
# plot accuracy during training
pyplot.subplot(212)
pyplot.title('Accuracy')
pyplot.ylabel('Accuracy')
pyplot.xlabel('Epoch')
pyplot.plot(history.history['accuracy'], label='train')
pyplot.plot(history.history['val_accuracy'], label='test')
pyplot.legend()
pyplot.show()


#emotion_model_info = emotion_model.fit_generator(
 #       train_generator,
 #       steps_per_epoch=28709 // 64,
  #      epochs=50,
   #     validation_data=validation_generator,
  #      validation_steps=7178 // 64)

# save model structure in jason file
model_json = emotion_model.to_json()
with open("emotion_model.json", "w") as json_file:
    json_file.write(model_json)

# save trained model weight in .h5 file
emotion_model.save_weights('emotion_model.h5')



