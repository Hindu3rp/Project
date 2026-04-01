import os
import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, redirect
from tensorflow.keras.models import Model
import sqlite3

# ----------------------------
# Flask App
# ----------------------------
app = Flask(__name__)



@app.route('/')
def index():
    return render_template('index.html')

# Add these new routes to your existing app.py file
# Place them after the existing routes but before the model loading section

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/upload')
def upload_page():
    return render_template('upload.html')

@app.route('/logout')
def logout():
    return redirect('/')

@app.route('/userlog', methods=['GET', 'POST'])
def userlog():
    if request.method == 'POST':

        connection = sqlite3.connect('user_data.db')
        cursor = connection.cursor()

        name = request.form['name']
        password = request.form['password']

        query = "SELECT name, password FROM user WHERE name = '"+name+"' AND password= '"+password+"'"
        cursor.execute(query)

        result = cursor.fetchall()

        if len(result) == 0:
            return render_template('index.html', msg='Sorry, Incorrect Credentials Provided,  Try Again')
        else:
            return render_template('upload.html')

    return render_template('index.html')




@app.route('/userreg', methods=['GET', 'POST'])
def userreg():
    if request.method == 'POST':

        connection = sqlite3.connect('user_data.db')
        cursor = connection.cursor()

        name = request.form['name']
        password = request.form['password']
        mobile = request.form['phone']
        email = request.form['email']
        
        print(name, mobile, email, password)

        command = """CREATE TABLE IF NOT EXISTS user(name TEXT, password TEXT, mobile TEXT, email TEXT)"""
        cursor.execute(command)

        cursor.execute("INSERT INTO user VALUES ('"+name+"', '"+password+"', '"+mobile+"', '"+email+"')")
        connection.commit()

        return render_template('index.html', msg='Successfully Registered')
    
    return render_template('index.html')


@app.route('/graph', methods=['GET', 'POST'])
def graph():
    
    images = ['http://127.0.0.1:5000/static/dice_score_curve.png',
              'http://127.0.0.1:5000/static/iou_curve.png',
              
              'http://127.0.0.1:5000/static/loss_curve.png']
    content=['Dice_Score Graph',
             'IOU_Curve',
             'Loss Curve']   
    
        
    return render_template('graph.html',images=images,content=content)
    


UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# ----------------------------
# Config
# ----------------------------
IMG_SIZE = 256
MODEL_PATH = "unet_attention_best.h5"

# ----------------------------
# Metrics & Loss
# ----------------------------
def dice_coef(y_true, y_pred, smooth=1.0):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2.*intersection + smooth) / (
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
    phi_g = Conv2D(inter_channels, 1, padding='same')(g)
    add = Add()([theta_x, phi_g])
    act = Activation('relu')(add)
    psi = Conv2D(1, 1, padding='same')(act)
    psi = Activation('sigmoid')(psi)
    return Multiply()([x, psi])

def build_unet_attention(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    from tensorflow.keras.layers import (
        Input, Conv2D, MaxPooling2D,
        UpSampling2D, Concatenate
    )

    inputs = Input(input_shape)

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
# Load Model (ONCE)
# ----------------------------
model = build_unet_attention()
model.load_weights(MODEL_PATH)
print("✅ Model loaded")

# ----------------------------
# Routes
# ----------------------------
@app.route("/images", methods=["GET", "POST"])
def images():
    if request.method == "POST":
        file = request.files["image"]
        path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(path)

        # Read image
        img = cv2.imread(path)
        img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img_norm = img_resized.astype(np.float32) / 255.0
        img_input = np.expand_dims(img_norm, axis=0)

        # Predict
        pred = model.predict(img_input)[0]
        mask = (pred > 0.5).astype(np.float32)

        # Metrics
        dice = float(dice_coef(mask, pred))
        iou  = float(iou_metric(mask, pred))
        loss = float(bce_dice_loss(mask, pred))

        # White overlay
        overlay = img_resized.copy()
        overlay[mask[:, :, 0] == 1] = [255, 255, 255]

        # Save results
        mask_path = os.path.join(RESULT_FOLDER, "mask.png")
        overlay_path = os.path.join(RESULT_FOLDER, "overlay.png")
        cv2.imwrite(mask_path, mask * 255)
        cv2.imwrite(overlay_path, overlay)

        return render_template(
            "results.html",
            original=path,
            mask=mask_path,
            overlay=overlay_path,
            dice=round(dice, 4),
            iou=round(iou, 4),
            loss=round(loss, 4)
        )

    return render_template("results.html")

# ----------------------------
# Run App
# ----------------------------
if __name__ == "__main__":
    app.run(debug=True)
