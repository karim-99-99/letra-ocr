#!/bin/bash
# Quick test script for OCR flow

echo "🧪 Testing Smart Notebook OCR Flow"
echo "===================================="

BASE_URL="http://localhost:8000"
OCR_URL="http://localhost:9000"

echo ""
echo "1️⃣  Testing OCR Service Health..."
curl -s "$OCR_URL/health" | jq '.' || echo "❌ OCR service not responding"

echo ""
echo "2️⃣  Testing Backend Health..."
curl -s "$BASE_URL/" | jq '.' || echo "❌ Backend not responding"

echo ""
echo "3️⃣  Registering test user..."
REGISTER_RESPONSE=$(curl -s -X POST "$BASE_URL/api/users/register" \
  -H "Content-Type: application/json" \
  -d '{
    "email": "test@example.com",
    "password": "testpass123"
  }')
echo "$REGISTER_RESPONSE" | jq '.'

echo ""
echo "4️⃣  Logging in..."
LOGIN_RESPONSE=$(curl -s -X POST "$BASE_URL/api/login?email=test@example.com&password=testpass123")
TOKEN=$(echo "$LOGIN_RESPONSE" | jq -r '.access_token // empty')
echo "Token received: ${TOKEN:0:20}..."

if [ -z "$TOKEN" ]; then
  echo "❌ Login failed!"
  exit 1
fi

echo ""
echo "5️⃣  Testing OCR endpoint (requires image file)..."
echo "   To test OCR, run:"
echo "   curl -X POST $BASE_URL/api/notes/ocr \\"
echo "     -H \"Authorization: Bearer $TOKEN\" \\"
echo "     -F \"file=@/path/to/your/image.jpg\""

echo ""
echo "✅ Basic tests completed!"
