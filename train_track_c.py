#!/usr/bin/env python3
"""Train Track C - V5: FINE TUNING + LR DECAY"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np
import cv2
from glob import glob
import random
import tensorflow as tf
from track_c_matcher import TrackCMatcher

print("="*60 + "\nTRACK C TRAINING - V5\n" + "="*60)

# 1. Dataset Loading (Same as before)
def create_pairs(data_dir, max_per_person=10):
    cl_files = sorted(glob(os.path.join(data_dir, 'contactless', '*.bmp')))
    ct_files = sorted(glob(os.path.join(data_dir, 'contact', '*.jpg')))
    
    person_map_cl = {int(os.path.basename(f).split('_')[0][1:]): [] for f in cl_files}
    for f in cl_files: person_map_cl[int(os.path.basename(f).split('_')[0][1:])].append(f)
        
    person_map_ct = {int(os.path.basename(f).split('_')[0]): [] for f in ct_files}
    for f in ct_files: person_map_ct[int(os.path.basename(f).split('_')[0])].append(f)
    
    person_ids = list(set(person_map_cl.keys()) & set(person_map_ct.keys()))
    pairs = []
    
    for pid in person_ids:
        cl = person_map_cl[pid]
        ct = person_map_ct[pid]
        # Genuine
        count = 0
        for cl_f in cl:
            for ct_f in ct:
                pairs.append((cl_f, ct_f, 1))
                count += 1
                if count >= max_per_person: break
            if count >= max_per_person: break
        # Impostor
        for _ in range(count):
            impostor = random.choice([p for p in person_ids if p != pid])
            if impostor in person_map_ct:
                pairs.append((random.choice(cl), random.choice(person_map_ct[impostor]), 0))
    random.shuffle(pairs)
    print(f"Loaded {len(pairs)} pairs")
    return pairs

# 2. Augmentation (Keep it!)
def augment_image(img):
    if img is None: return None
    if random.random() > 0.5: return img
    
    # Rotation
    angle = random.uniform(-10, 10)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    return img

def preprocess_image(img, apply_augmentation=False):
    if img is None: return None
    img = cv2.resize(img, (224, 224))
    if apply_augmentation: img = augment_image(img)
    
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

def load_batch(pairs, batch_size=32, apply_augmentation=False):
    indices = list(range(len(pairs)))
    random.shuffle(indices)
    for i in range(0, len(indices), batch_size):
        batch_idx = indices[i:i+batch_size]
        X_cl, X_ct, y = [], [], []
        for idx in batch_idx:
            cl_path, ct_path, label = pairs[idx]
            cl_img = cv2.imread(cl_path)
            ct_img = cv2.imread(ct_path)
            cl_proc = preprocess_image(cl_img, apply_augmentation)
            ct_proc = preprocess_image(ct_img, apply_augmentation)
            if cl_proc is not None and ct_proc is not None:
                X_cl.append(cl_proc); X_ct.append(ct_proc); y.append(label)
        if len(y) > 0: yield [np.array(X_cl), np.array(X_ct)], np.array(y)

# 3. Training Loop
def train():
    username = os.environ.get('USER', 'tech')
    data_dir = f'/home/{username}/track_c_project/data/organized_data'
    models_dir = f'/home/{username}/track_c_project/models'
    
    train_pairs = create_pairs(os.path.join(data_dir, 'train'), 10)
    val_pairs = create_pairs(os.path.join(data_dir, 'test'), 5)
    
    matcher = TrackCMatcher()
    # Start with standard LR
    initial_lr = 1e-4
    matcher.compile_model(learning_rate=initial_lr)
    
    epochs = 30
    best_val_acc = 0
    patience_counter = 0
    
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs} (LR: {initial_lr:.6f})")
        
        # Train
        train_loss, train_acc = [], []
        for X, y in load_batch(train_pairs, 32, True):
            metrics = matcher.model.train_on_batch(X, y)
            train_loss.append(metrics[0]); train_acc.append(metrics[1])
            
        # Val
        val_loss, val_acc = [], []
        for X, y in load_batch(val_pairs, 32, False):
            metrics = matcher.model.test_on_batch(X, y)
            val_loss.append(metrics[0]); val_acc.append(metrics[1])
            
        t_acc = np.mean(train_acc)
        v_acc = np.mean(val_acc)
        print(f"  Train: loss={np.mean(train_loss):.4f}, acc={t_acc:.4f}")
        print(f"  Val:   loss={np.mean(val_loss):.4f}, acc={v_acc:.4f} [Gap: {abs(t_acc-v_acc):.3f}]")
        
        # Save Best
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            matcher.save(os.path.join(models_dir, 'track_c_model_best_v5.h5'))
            patience_counter = 0
        else:
            patience_counter += 1
            # LR Decay Logic: If no improvement for 3 epochs, drop LR
            if patience_counter == 3:
                initial_lr = initial_lr * 0.2
                tf.keras.backend.set_value(matcher.model.optimizer.learning_rate, initial_lr)
                print(f"  ! Decay LR to {initial_lr:.6f}")
                
        if patience_counter >= 8:
            print("Early Stopping"); break

    matcher.save(os.path.join(models_dir, 'track_c_model_v5.h5'))

if __name__ == '__main__': train()
