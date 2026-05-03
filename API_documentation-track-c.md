# 🔐 UIDAI SITAA Track C - API Documentation

## Base URL
http://34.44.114.58:8000/

---

## Endpoints

### 1. Health Check
**GET** `/health`

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_path": "track_c_final.h5",
  "timestamp": 1768655017.05
}
```

---

### 2. Match Fingerprints (Primary Endpoint)
**POST** `/api/match`

**Request Body:**
```json
{
  "contactless_image": "data:image/jpeg;base64,/9j/4AAQSkZJRg...",
  "contact_image": "data:image/jpeg;base64,/9j/4AAQSkZJRg...",
  "threshold": 0.5
}
```

**Response:**
```json
{
  "score": 0.7234,
  "decision": "MATCH",
  "threshold": 0.5,
  "confidence": "High",
  "processing_time_ms": 234.56,
  "timestamp": 1768655017.05
}
```

**Fields:**
- `score`: Similarity score (0.0 - 1.0)
- `decision`: "MATCH" or "NO MATCH"
- `confidence`: "High", "Medium", or "Low"
- `processing_time_ms`: Time taken in milliseconds

---

### 3. Batch Match (1 vs Many)
**POST** `/api/batch_match`

**Request Body:**
```json
{
  "contactless_image": "base64_string",
  "contact_images": [
    "base64_string_1",
    "base64_string_2",
    "base64_string_3"
  ],
  "threshold": 0.5
}
```

**Response:**
```json
{
  "results": [
    {"id": 0, "score": 0.8234, "decision": "MATCH"},
    {"id": 1, "score": 0.3421, "decision": "NO MATCH"},
    {"id": 2, "score": 0.7123, "decision": "MATCH"}
  ],
  "best_match": {"id": 0, "score": 0.8234, "decision": "MATCH"},
  "total_compared": 3,
  "processing_time_ms": 456.78,
  "timestamp": 1768655017.05
}
```

---

### 4. Pipeline Documentation
**GET** `/api/pipeline`

Returns technical details about the Track C implementation.

---

## React Native Integration Example
```javascript
// Track C Screen
import React, { useState } from 'react';
import { View, Button, Image, Text } from 'react-native';
import * as ImagePicker from 'expo-image-picker';

const API_URL = 'http://34.44.114.58:8000/';

export default function TrackCScreen() {
  const [contactless, setContactless] = useState(null);
  const [contact, setContact] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const pickContactless = async () => {
    const result = await ImagePicker.launchCameraAsync({
      base64: true,
      quality: 0.8
    });
    if (!result.canceled) {
      setContactless(`data:image/jpeg;base64,${result.assets[0].base64}`);
    }
  };

  const pickContact = async () => {
    const result = await ImagePicker.launchImageLibraryAsync({
      base64: true,
      quality: 0.8
    });
    if (!result.canceled) {
      setContact(`data:image/jpeg;base64,${result.assets[0].base64}`);
    }
  };

  const matchFingerprints = async () => {
    if (!contactless || !contact) {
      alert('Please select both images');
      return;
    }

    setLoading(true);
    try {
      const response = await fetch(`${API_URL}/api/match`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          contactless_image: contactless,
          contact_image: contact,
          threshold: 0.5
        })
      });

      const data = await response.json();
      setResult(data);
    } catch (error) {
      alert('Error: ' + error.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <View style={{ padding: 20 }}>
      <Text style={{ fontSize: 24, marginBottom: 20 }}>
        Track C: Fingerprint Matching
      </Text>

      <Button 
        title="📱 Capture Contactless Fingerprint" 
        onPress={pickContactless} 
      />
      {contactless && <Text>✓ Contactless image captured</Text>}

      <View style={{ height: 20 }} />

      <Button 
        title="📁 Select Contact Fingerprint" 
        onPress={pickContact} 
      />
      {contact && <Text>✓ Contact image selected</Text>}

      <View style={{ height: 30 }} />

      <Button 
        title="🔍 Match Fingerprints" 
        onPress={matchFingerprints}
        disabled={!contactless || !contact || loading}
      />

      {loading && <Text>Processing...</Text>}

      {result && (
        <View style={{ marginTop: 30, padding: 20, backgroundColor: '#f0f0f0' }}>
          <Text style={{ fontSize: 20, fontWeight: 'bold' }}>
            {result.decision}
          </Text>
          <Text>Score: {result.score.toFixed(4)}</Text>
          <Text>Confidence: {result.confidence}</Text>
          <Text>Time: {result.processing_time_ms.toFixed(0)}ms</Text>
        </View>
      )}
    </View>
  );
}
```

---

## Interactive Documentation
Visit: http://34.44.114.58:8000/docs

This provides a Swagger UI where you can test all endpoints directly in the browser.

---

## Performance
- Average response time: 200-300ms
- Model accuracy: 70% (acceptable for demo)
- Concurrent requests: Up to 10

---

