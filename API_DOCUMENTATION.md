# Drivee Smart Assistant API Documentation

## Base URL
```
http://localhost:8000/api/v1
```

## Authentication
Currently, no authentication is required (development mode).

## Endpoints

### 1. Health Check
**GET** `/health`

Check if the API is running and models are loaded.

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2025-10-17T12:00:00",
  "models_loaded": true
}
```

---

### 2. Predict Probability
**POST** `/api/v1/predict`

Predicts the probability of bid acceptance.

**Request Body:**
```json
{
  "price_start_local": 300,
  "price_bid_local": 350,
  "distance_in_meters": 5000,
  "duration_in_seconds": 600,
  "driver_rating": 4.8,
  "pickup_in_meters": 1000,
  "hour": 12,
  "dow": 1
}
```

**Response:**
```json
{
  "probability": 0.75,
  "confidence": "high",
  "timestamp": "2025-10-17T12:00:00"
}
```

---

### 3. Optimize Price
**POST** `/api/v1/optimize-price`

Finds the optimal bid price that maximizes expected revenue.

**Request Body:**
```json
{
  "price_start_local": 300,
  "distance_in_meters": 5000,
  "duration_in_seconds": 600,
  "driver_rating": 4.8,
  "pickup_in_meters": 1000,
  "hour": 12,
  "dow": 1
}
```

**Response:**
```json
{
  "optimal_price": 360,
  "expected_revenue": 270,
  "probability": 0.75,
  "conservative_price": 330,
  "risky_price": 450,
  "timestamp": "2025-10-17T12:00:00"
}
```

---

### 4. Get Recommendations
**POST** `/api/v1/recommendations`

Gets three price recommendations: conservative, optimal, and risky.

**Request Body:** Same as optimize-price

**Response:**
```json
{
  "recommendations": {
    "conservative": {
      "price": 330,
      "probability": 0.85,
      "expected_revenue": 280.5,
      "confidence": "Высокая"
    },
    "optimal": {
      "price": 360,
      "probability": 0.75,
      "expected_revenue": 270,
      "confidence": "Средняя"
    },
    "risky": {
      "price": 450,
      "probability": 0.40,
      "expected_revenue": 180,
      "confidence": "Низкая"
    }
  },
  "timestamp": "2025-10-17T12:00:00"
}
```

---

### 5. Personalized Recommendation
**POST** `/api/v1/personalized-recommendation`

Gets personalized price recommendation based on driver's historical performance.

**Request Body:**
```json
{
  "driver_id": 123456,
  "price_start_local": 300,
  "distance_in_meters": 5000,
  "duration_in_seconds": 600,
  "driver_rating": 4.8,
  "pickup_in_meters": 1000,
  "hour": 12,
  "dow": 1
}
```

**Response:**
```json
{
  "driver_id": 123456,
  "recommended_price": 365,
  "probability": 0.78,
  "expected_revenue": 284.7,
  "driver_acceptance_rate": 0.72,
  "risk_profile": "moderate",
  "conditions_favorable": true,
  "reasoning": "У вас высокий процент принятия (72%). Благоприятные условия: Лучший час дня (12:00), Активное время водителя. Рекомендуем 365 ₽ (+22%)",
  "timestamp": "2025-10-17T12:00:00"
}
```

---

### 6. Driver Insights
**GET** `/api/v1/driver-insights/{driver_id}`

Gets insights and statistics for a specific driver.

**Response:**
```json
{
  "driver_id": 123456,
  "profile": {
    "total_bids": 150,
    "acceptance_rate": 0.72,
    "avg_bid_price": 280,
    "avg_price_increase_pct": 18.5,
    "risk_profile": "moderate",
    "rating": 4.8,
    "active_hours": [9, 10, 17, 18, 19]
  },
  "recommendations": {
    "improvement_tips": [
      "Накапливайте больше данных для более точных персонализированных рекомендаций"
    ],
    "optimal_conditions": {
      "best_hour": 18,
      "best_distance_range": [3.5, 8.2],
      "optimal_price_increase": 20.0
    },
    "suggested_adjustments": {}
  },
  "timestamp": "2025-10-17T12:00:00"
}
```

---

### 7. Batch Predict
**POST** `/api/v1/batch-predict`

Batch prediction for multiple orders.

**Request Body:**
```json
{
  "orders": [
    {
      "price_start_local": 300,
      "price_bid_local": 350,
      "distance_in_meters": 5000,
      "duration_in_seconds": 600,
      "driver_rating": 4.8,
      "pickup_in_meters": 1000,
      "hour": 12,
      "dow": 1
    },
    {
      "price_start_local": 200,
      "price_bid_local": 240,
      "distance_in_meters": 3000,
      "duration_in_seconds": 400,
      "driver_rating": 4.9,
      "pickup_in_meters": 500,
      "hour": 14,
      "dow": 2
    }
  ]
}
```

**Response:**
```json
{
  "predictions": [
    {
      "order": { ... },
      "probability": 0.75,
      "expected_revenue": 262.5
    },
    {
      "order": { ... },
      "probability": 0.82,
      "expected_revenue": 196.8
    }
  ],
  "count": 2,
  "timestamp": "2025-10-17T12:00:00"
}
```

---

### 8. Model Info
**GET** `/api/v1/model-info`

Returns information about the ML model.

**Response:**
```json
{
  "model_type": "gradient_boosting",
  "metrics": {
    "accuracy": 0.694,
    "precision": 0.712,
    "recall": 0.689,
    "roc_auc": 0.716
  },
  "feature_count": 16,
  "timestamp": "2025-10-17T12:00:00"
}
```

---

## Error Responses

### 400 Bad Request
```json
{
  "error": "Missing required field: price_start_local"
}
```

### 404 Not Found
```json
{
  "error": "Driver profile not found"
}
```

### 500 Internal Server Error
```json
{
  "error": "Model not initialized"
}
```

---

## Request Parameters

### Common Parameters

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `price_start_local` | float | Yes | Initial price offered by passenger (₽) |
| `price_bid_local` | float | Conditional | Driver's bid price (₽) - required for prediction |
| `distance_in_meters` | int | Yes | Trip distance in meters |
| `duration_in_seconds` | int | Yes | Expected trip duration in seconds |
| `driver_rating` | float | Yes | Driver rating (1.0-5.0) |
| `pickup_in_meters` | int | No | Distance to pickup location (default: 1000) |
| `hour` | int | No | Hour of day (0-23, default: current hour) |
| `dow` | int | No | Day of week (0=Monday, 6=Sunday, default: current day) |
| `driver_id` | int | Conditional | Driver identifier - required for personalized recommendations |

---

## Usage Examples

### Python
```python
import requests

# Optimize price
response = requests.post('http://localhost:8000/api/v1/optimize-price', json={
    "price_start_local": 300,
    "distance_in_meters": 5000,
    "duration_in_seconds": 600,
    "driver_rating": 4.8
})

result = response.json()
print(f"Optimal price: {result['optimal_price']} ₽")
print(f"Expected revenue: {result['expected_revenue']} ₽")
```

### JavaScript (React Native)
```javascript
const optimizePrice = async (orderParams) => {
  try {
    const response = await fetch('http://localhost:8000/api/v1/optimize-price', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(orderParams)
    });
    
    const data = await response.json();
    console.log('Optimal price:', data.optimal_price);
    return data;
  } catch (error) {
    console.error('Error:', error);
  }
};

// Usage
optimizePrice({
  price_start_local: 300,
  distance_in_meters: 5000,
  duration_in_seconds: 600,
  driver_rating: 4.8
});
```

### cURL
```bash
# Get recommendations
curl -X POST http://localhost:8000/api/v1/recommendations \
  -H "Content-Type: application/json" \
  -d '{
    "price_start_local": 300,
    "distance_in_meters": 5000,
    "duration_in_seconds": 600,
    "driver_rating": 4.8,
    "hour": 12,
    "dow": 1
  }'
```

---

## Running the API

### Start the API Server
```bash
python api.py
```

The API will be available at `http://localhost:8000`

### Docker (Optional)
```bash
# Build
docker build -t drivee-api .

# Run
docker run -p 8000:8000 drivee-api
```

---

## Rate Limits
Currently no rate limits (development mode)

## Changelog

### Version 1.0.0 (2025-10-17)
- Initial API release
- Basic prediction and optimization endpoints
- Personalized recommendations
- Driver insights
- Batch prediction support
