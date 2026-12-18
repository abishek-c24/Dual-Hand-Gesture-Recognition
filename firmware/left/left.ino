#include <Wire.h>
#include <atomic>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>

#define HAND_ID "L"
#define SERVICE_UUID        "12345678-1234-1234-1234-1234567890ab"
#define CHARACTERISTIC_UUID "f290f8c2-06e7-41de-bb1c-29289b0bd016"
#define MPU_ADDR 0x68

// ⚠️ Calibrate these for YOUR left-hand MPU6050 (different from right!)
const int16_t AX_OFF = -1700;
const int16_t AY_OFF = -120;
const int16_t AZ_OFF = 16500;

const int flexPins[5] = {13, 12, 14, 33, 32};

#define AVG_N 5
int16_t ax, ay, az;
int axBuf[AVG_N], ayBuf[AVG_N], azBuf[AVG_N];
int bufIndex = 0;

BLECharacteristic *pCharacteristic;
std::atomic<bool> deviceConnected{false};
BLEServer *pServer;

unsigned long lastSend = 0;
const unsigned long SEND_INTERVAL = 50;

class ServerCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer*) { deviceConnected = true; }
  void onDisconnect(BLEServer* s) {
    deviceConnected = false;
    delay(500);
    s->startAdvertising();
  }
};

bool readMPU() {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((uint8_t)MPU_ADDR, (size_t)6, true) != 6) return false;

  ax = -((Wire.read() << 8 | Wire.read()) - AX_OFF);
  ay = (Wire.read() << 8 | Wire.read()) - AY_OFF;
  az = -((Wire.read() << 8 | Wire.read()) - AZ_OFF);
  return true;
}

int avg(int *buf) {
  long s = 0;
  for (int i = 0; i < AVG_N; i++) s += buf[i];
  return s / AVG_N;
}

void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22);
  Wire.setClock(400000);

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B); Wire.write(0);
  Wire.endTransmission(true);

  BLEDevice::init("LEFT_HAND");
  pServer = BLEDevice::createServer();
  pServer->setCallbacks(new ServerCallbacks());

  BLEService *service = pServer->createService(SERVICE_UUID);
  pCharacteristic = service->createCharacteristic(
                      CHARACTERISTIC_UUID,
                      BLECharacteristic::PROPERTY_NOTIFY);
  pCharacteristic->addDescriptor(new BLE2902());
  service->start();

  BLEAdvertising *adv = BLEDevice::getAdvertising();
  adv->addServiceUUID(SERVICE_UUID);
  adv->setScanResponse(true);
  adv->start();

  Serial.println("✅ LEFT HAND READY");
}

void loop() {
  if (!readMPU()) {
    delay(20);
    return;
  }
  axBuf[bufIndex] = ax;
  ayBuf[bufIndex] = ay;
  azBuf[bufIndex] = az;
  bufIndex = (bufIndex + 1) % AVG_N;

  if (millis() - lastSend < SEND_INTERVAL) return;
  lastSend = millis();

  int axF = avg(axBuf), ayF = avg(ayBuf), azF = avg(azBuf);

  int flex[5];
  for (int i = 0; i < 5; i++) flex[i] = analogRead(flexPins[i]);

  char buf[140];
  snprintf(buf, sizeof(buf),
    "HAND:%s AX:%d AY:%d AZ:%d F1:%d F2:%d F3:%d F4:%d F5:%d",
    HAND_ID, axF, ayF, azF,
    flex[0], flex[1], flex[2], flex[3], flex[4]);

  if (deviceConnected) {
    // One complete frame fits the default 20-byte BLE payload.
    uint8_t frame[17] = {HAND_ID[0]};
    const int values[] = {flex[0], flex[1], flex[2], flex[3], flex[4], axF, ayF, azF};
    for (int i = 0; i < 8; ++i) {
      uint16_t value = static_cast<uint16_t>(values[i]);
      frame[1 + 2*i] = value & 0xff;
      frame[2 + 2*i] = value >> 8;
    }
    pCharacteristic->setValue(frame, sizeof(frame));
    pCharacteristic->notify();
  }
  Serial.println(buf);
}
