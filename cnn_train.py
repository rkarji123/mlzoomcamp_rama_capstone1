import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_gen2 = ImageDataGenerator(rescale = 1/255,
                               shear_range = 0.2,
                               zoom_range = 0.2,
                               horizontal_flip = True)

training_set2 = train_gen2.flow_from_directory('dataset/training_set',
                                             batch_size = 32,
                                             target_size = (96, 96),
                                             class_mode = 'binary')

val_gen2 = ImageDataGenerator(rescale = 1/255)

val_set2 = val_gen2.flow_from_directory('dataset/test_set',
                                             batch_size = 32,
                                             target_size = (96, 96),
                                             class_mode = 'binary')

#as usual we will start with sequential layers

cnn2 = tf.keras.models.Sequential()

#step 1
# we will add convolution layer first
cnn2.add(tf.keras.layers.Conv2D(input_shape = [96,96,3],filters = 32,kernel_size=3,activation='relu'))
#lets add batch normalization layer
cnn2.add(tf.keras.layers.BatchNormalization())
# we will add max pooling layer
cnn2.add(tf.keras.layers.MaxPool2D(pool_size=2, strides=2))

#step 2
#again we will add one more convolution layer
cnn2.add(tf.keras.layers.Conv2D(filters = 64,kernel_size=3,activation='relu'))
#lets add batch normalization layer
cnn2.add(tf.keras.layers.BatchNormalization())
#again we will pooling layer
cnn2.add(tf.keras.layers.MaxPool2D(pool_size=2, strides=2))

#step 3
#again we will add one more convolution layer
cnn2.add(tf.keras.layers.Conv2D(filters = 128,kernel_size=3,activation='relu'))
#lets add batch normalization layer
cnn2.add(tf.keras.layers.BatchNormalization())
#again we will pooling layer
cnn2.add(tf.keras.layers.MaxPool2D(pool_size=2, strides=2))

#step 4
#again we will add one more convolution layer
cnn2.add(tf.keras.layers.Conv2D(filters = 256,kernel_size=3,activation='relu'))
#lets add batch normalization layer
cnn2.add(tf.keras.layers.BatchNormalization())
#again we will pooling layer
cnn2.add(tf.keras.layers.MaxPool2D(pool_size=2, strides=2))

#forget to add flatten layer
cnn2.add(tf.keras.layers.Flatten())

#we will add fully connected layer
cnn2.add(tf.keras.layers.Dense(units=128,activation='relu'))

#add a dropout layer
cnn2.add(tf.keras.layers.Dropout(0.4))

#now will add o/p layer
cnn2.add(tf.keras.layers.Dense(units=1,activation='sigmoid'))

cnn2.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),loss='binary_crossentropy',metrics = ['accuracy'])

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        'best_cnn.keras', monitor='val_accuracy', save_best_only=True, verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=3, min_lr=1e-5, verbose=1
    )
]

cnn2.fit(x=training_set2,validation_data = val_set2,callbacks=callbacks,epochs =25)