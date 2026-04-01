import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Model

# ----------------------------
# Config
# ----------------------------
IMG_SIZE = 256
MODEL_PATH = "unet_attention_best.h5"
IMAGE_PATH = "A1.png"

# ----------------------------
# Metrics & Loss
# ----------------------------
def dice_coef(y_true, y_pred, smooth=1.0):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth
    )

def iou_metric(y_true, y_pred, smooth=1.0):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    union = tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)

def bce_dice_loss(y_true, y_pred):
    bce = tf.keras.losses.BinaryCrossentropy()(y_true, y_pred)
    dice_loss = 1 - dice_coef(y_true, y_pred)
    return bce + dice_loss

# ----------------------------
# Attention U-Net
# ----------------------------
def attention_gate(x, g, inter_channels):
    from tensorflow.keras.layers import Conv2D, Multiply, Add, Activation
    theta_x = Conv2D(inter_channels, 1, padding='same')(x)
    phi_g   = Conv2D(inter_channels, 1, padding='same')(g)
    add     = Add()([theta_x, phi_g])
    act     = Activation('relu')(add)
    psi     = Conv2D(1, 1, padding='same')(act)
    psi     = Activation('sigmoid')(psi)
    return Multiply()([x, psi])

def build_unet_attention(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    from tensorflow.keras.layers import (
        Input, Conv2D, MaxPooling2D,
        UpSampling2D, Concatenate
    )

    inputs = Input(input_shape)

    # Encoder
    c1 = Conv2D(64,3,activation='relu',padding='same')(inputs)
    c1 = Conv2D(64,3,activation='relu',padding='same')(c1)
    p1 = MaxPooling2D()(c1)

    c2 = Conv2D(128,3,activation='relu',padding='same')(p1)
    c2 = Conv2D(128,3,activation='relu',padding='same')(c2)
    p2 = MaxPooling2D()(c2)

    c3 = Conv2D(256,3,activation='relu',padding='same')(p2)
    c3 = Conv2D(256,3,activation='relu',padding='same')(c3)
    p3 = MaxPooling2D()(c3)

    c4 = Conv2D(512,3,activation='relu',padding='same')(p3)
    c4 = Conv2D(512,3,activation='relu',padding='same')(c4)

    # Decoder with Attention
    u3 = UpSampling2D()(c4)
    a3 = attention_gate(c3, u3, 256)
    u3 = Concatenate()([u3, a3])
    c5 = Conv2D(256,3,activation='relu',padding='same')(u3)
    c5 = Conv2D(256,3,activation='relu',padding='same')(c5)

    u2 = UpSampling2D()(c5)
    a2 = attention_gate(c2, u2, 128)
    u2 = Concatenate()([u2, a2])
    c6 = Conv2D(128,3,activation='relu',padding='same')(u2)
    c6 = Conv2D(128,3,activation='relu',padding='same')(c6)

    u1 = UpSampling2D()(c6)
    a1 = attention_gate(c1, u1, 64)
    u1 = Concatenate()([u1, a1])
    c7 = Conv2D(64,3,activation='relu',padding='same')(u1)
    c7 = Conv2D(64,3,activation='relu',padding='same')(c7)

    outputs = Conv2D(1,1,activation='sigmoid')(c7)
    return Model(inputs, outputs)

# ----------------------------
# Load model
# ----------------------------
model = build_unet_attention()
model.load_weights(MODEL_PATH)
print("✅ Model loaded successfully")

# ----------------------------
# Image preprocessing
# ----------------------------
img = cv2.imread(IMAGE_PATH)
img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img_norm = img_resized.astype(np.float32) / 255.0
img_input = np.expand_dims(img_norm, axis=0)

# ----------------------------
# Prediction
# ----------------------------
pred = model.predict(img_input)[0]      # probability map
mask = (pred > 0.5).astype(np.float32)  # binary mask

# ----------------------------
# Metrics (self-consistency)
# ----------------------------
dice = dice_coef(mask, pred).numpy()
iou  = iou_metric(mask, pred).numpy()
loss = bce_dice_loss(mask, pred).numpy()

print(f"Dice Coefficient  : {dice:.4f}")
print(f"IoU Metric        : {iou:.4f}")
print(f"Loss (BCE + Dice) : {loss:.4f}")

# ----------------------------
# PURE WHITE SEGMENT OVERLAY
# ----------------------------
overlay = img_resized.copy()
overlay[mask[:, :, 0] == 1] = [255, 255, 255]

# ----------------------------
# Display results
# ----------------------------
plt.figure(figsize=(16,5))

plt.subplot(1,3,1)
plt.title("Original Image")
plt.imshow(cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.subplot(1,3,2)
plt.title("Predicted Mask")
plt.imshow(mask[:, :, 0], cmap='gray')
plt.axis("off")

plt.subplot(1,3,3)
plt.title(
    f"Overlay (White)\nDice={dice:.3f} | IoU={iou:.3f} | Loss={loss:.3f}"
)
plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.tight_layout()
plt.show()
