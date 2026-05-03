#!/usr/bin/env python3
"""Track C Matcher - V5: FINE TUNING (Fixed Missing Methods)"""
import os
import tensorflow as tf
from tensorflow.keras import layers, Model
import numpy as np
import cv2

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e: print(e)

class TrackCMatcher:
    def __init__(self, model_path=None):
        self.threshold = 0.5
        self.input_size = (224, 224)
        if model_path and os.path.exists(model_path):
            print(f"Loading model from {model_path}")
            self.model = tf.keras.models.load_model(model_path)
        else:
            print("Building new model (V5: Fine Tuning)")
            self.model = self.build_siamese_network()

    def build_feature_extractor(self):
        base_model = tf.keras.applications.MobileNetV2(
            include_top=False,
            input_shape=(*self.input_size, 3),
            weights='imagenet',
            alpha=1.0
        )
        
        # V5 Logic: Unfreeze top 50 layers
        base_model.trainable = True
        for layer in base_model.layers[:-50]:
            layer.trainable = False
            
        x = base_model.output
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.3)(x)
        
        return Model(inputs=base_model.input, outputs=x, name='feature_extractor')

    def build_siamese_network(self):
        feature_extractor = self.build_feature_extractor()
        
        input_contactless = layers.Input(shape=(*self.input_size, 3), name='contactless')
        input_contact = layers.Input(shape=(*self.input_size, 3), name='contact')
        
        feat_cl = feature_extractor(input_contactless)
        feat_ct = feature_extractor(input_contact)
        
        # L1 Distance
        diff = layers.Lambda(lambda x: tf.abs(x[0] - x[1]))([feat_cl, feat_ct])
        
        # Classifier
        x = layers.Dense(64, activation='relu')(diff)
        x = layers.Dropout(0.4)(x)
        similarity = layers.Dense(1, activation='sigmoid')(x)
        
        return Model(inputs=[input_contactless, input_contact], outputs=similarity)

    def preprocess(self, image):
        img = cv2.resize(image, self.input_size)
        if len(img.shape) == 3:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
            enhanced = cv2.merge([l, a, b])
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
        else:
            enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
        return enhanced.astype(np.float32) / 255.0

    # --- MISSING METHODS RESTORED BELOW ---
    
    def compare(self, contactless_img, contact_img):
        contactless = self.preprocess(contactless_img)
        contact = self.preprocess(contact_img)
        
        contactless = np.expand_dims(contactless, axis=0)
        contact = np.expand_dims(contact, axis=0)
        
        score = self.model.predict([contactless, contact], verbose=0)[0][0]
        return float(score)

    def match(self, contactless_img, contact_img):
        score = self.compare(contactless_img, contact_img)
        decision = "MATCH" if score >= self.threshold else "NO MATCH"
        
        return {
            'decision': decision,
            'score': score,
            'threshold': self.threshold
        }

    def compile_model(self, learning_rate=1e-4):
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        print(f"Trainable params: {np.sum([tf.keras.backend.count_params(w) for w in self.model.trainable_weights]):,}")

    def save(self, filepath):
        self.model.save(filepath)
        print(f"✓ Saved to {filepath}")

if __name__ == '__main__':
    matcher = TrackCMatcher()
    matcher.compile_model()
