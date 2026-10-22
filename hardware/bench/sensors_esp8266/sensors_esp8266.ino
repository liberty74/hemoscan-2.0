// HemoScan bench: the sensor node on an ESP8266 (NodeMCU).
//
// Five times a second it posts to the CyberDeck (POST /api/bench/device):
// which sensors are present, the pull in g from the MPU6050 (and whether it
// was shaken), a finger and the pulse from the MAX30102. The deck answers with
// commands: "beep" sounds the buzzer and blinks the board LED.
// Every sensor is optional; with none attached it still reports in and beeps.
//
// Wiring (I2C on shared wires): SDA = D2, SCL = D1, 3V3 and GND; buzzer + on D5.
// Wi-Fi is set from a phone: join "HemoScan-Sensors", the setup page opens.
// Hold the FLASH button for 3 s to open that setup again. The setup page closes
// by itself after 3 minutes; a minute without the deck restarts the board, so it
// finds the hotspot again after the phone had it switched off.
//
// Pulse and SpO2 here are a sensor demonstration, not a blood test.

#include <ArduinoJson.h>
#include <ESP8266HTTPClient.h>
#include <ESP8266WiFi.h>
#include <WiFiManager.h>
#include <WiFiUdp.h>
#include <Wire.h>

#include "MAX30105.h"
#include "heartRate.h"
#include "secrets.h"

#define FW_VERSION "sensors-1.0"
#define DEVICE_ID "sensors-esp8266"
#define AP_NAME "HemoScan-Sensors"
#define DISCOVERY_PORT 48765

#define PIN_SDA 4        // D2
#define PIN_SCL 5        // D1
#define PIN_BUZZER 14    // D5
#define PIN_LED 2        // D4, the blue LED on the board, lights on LOW
#define PIN_FLASH 0      // D3, the FLASH button
#define BUZZER_ACTIVE 0  // 1 = active buzzer (sounds by itself on 3.3 V)

#define MPU_ADDR 0x68
#define PULSE_ADDR 0x57

WiFiManager wm;
WiFiUDP udp;
MAX30105 pulse;

IPAddress hubIp;
uint16_t hubPort = HUB_PORT;
bool haveMpu = false, havePulse = false, portal = false, shaken = false;
float lastG = 1.0;
bool finger = false;
const byte RATE_SIZE = 4;
byte rates[RATE_SIZE];
byte rateSpot = 0;
unsigned long lastBeat = 0;
int avgBpm = 0;
unsigned long nextPost = 0, nextMpu = 0, lastOk = 0, flashSince = 0;

bool present(uint8_t addr) {
  Wire.beginTransmission(addr);
  return Wire.endTransmission() == 0;
}

void led(bool on) { digitalWrite(PIN_LED, on ? LOW : HIGH); }

void beep(int ms) {
  led(true);
#if BUZZER_ACTIVE
  digitalWrite(PIN_BUZZER, HIGH);
  delay(ms);
  digitalWrite(PIN_BUZZER, LOW);
#else
  tone(PIN_BUZZER, 2000, ms);
  delay(ms);
#endif
  led(false);
}

// ---------- MPU6050 ----------
int16_t readInt16() {
  uint8_t hi = Wire.read();
  uint8_t lo = Wire.read();
  return (int16_t)((hi << 8) | lo);
}

bool mpuWake() {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B);
  Wire.write(0);
  return Wire.endTransmission() == 0;
}

bool mpuReadG(float &g) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((uint8_t)MPU_ADDR, (uint8_t)6) != 6) return false;
  float ax = readInt16();
  float ay = readInt16();
  float az = readInt16();
  g = sqrt(ax * ax + ay * ay + az * az) / 16384.0;
  return true;
}

// ---------- MAX30102 ----------
void pollPulse() {
  if (!havePulse) return;
  pulse.check();
  while (pulse.available()) {
    long ir = pulse.getFIFOIR();
    pulse.nextSample();
    finger = ir > 50000;
    if (!finger) {
      avgBpm = 0;
      rateSpot = 0;
      lastBeat = 0;
      memset(rates, 0, sizeof(rates));
      continue;
    }
    if (checkForBeat(ir)) {
      unsigned long now = millis();
      if (lastBeat != 0) {
        float bpm = 60000.0 / (now - lastBeat);
        if (bpm > 30 && bpm < 200) {
          rates[rateSpot++] = (byte)bpm;
          rateSpot %= RATE_SIZE;
          int sum = 0, n = 0;
          for (byte i = 0; i < RATE_SIZE; i++) {
            if (rates[i]) {
              sum += rates[i];
              n++;
            }
          }
          avgBpm = sum / n;
        }
      }
      lastBeat = now;
    }
  }
}

// ---------- the CyberDeck ----------
// The deck may answer from several addresses; only one in our own subnet is reachable.
bool sameSubnet(IPAddress a) {
  IPAddress me = WiFi.localIP(), mask = WiFi.subnetMask();
  for (int i = 0; i < 4; i++)
    if ((a[i] & mask[i]) != (me[i] & mask[i])) return false;
  return true;
}

void listenForHub() {
  int n = udp.parsePacket();
  if (n <= 0) return;
  char buf[96];
  int len = udp.read(buf, sizeof(buf) - 1);
  if (len <= 0) return;
  buf[len] = 0;
  JsonDocument d;
  if (deserializeJson(d, buf) || !(d["hemoscan_hub"] | 0)) return;
  if (!sameSubnet(udp.remoteIP())) return;
  hubIp = udp.remoteIP();
  hubPort = d["port"] | HUB_PORT;
}

void postToHub() {
  if (WiFi.status() != WL_CONNECTED) return;
  JsonDocument out;
  out["device_id"] = DEVICE_ID;
  out["kind"] = "sensors";
  out["fw"] = FW_VERSION;
  out["rssi"] = WiFi.RSSI();
  out["uptime_s"] = millis() / 1000;
  JsonObject s = out["sensors"].to<JsonObject>();
  s["has_mpu"] = haveMpu;
  s["has_pulse"] = havePulse;
  s["g"] = lastG;
  s["shake"] = shaken;
  s["finger"] = finger;
  s["bpm"] = finger ? avgBpm : 0;
  String body;
  serializeJson(out, body);

  WiFiClient client;
  HTTPClient http;
  http.begin(client, "http://" + hubIp.toString() + ":" + String(hubPort) + "/api/bench/device");
  http.setTimeout(700);
  http.addHeader("Content-Type", "application/json");
  http.addHeader("X-Device-Key", DEVICE_KEY);
  int code = http.POST(body);
  if (code == 200) {
    JsonDocument in;
    if (!deserializeJson(in, http.getString())) {
      shaken = false;  // reported
      lastOk = millis();
      int beeps = in["commands"]["beep"] | 0;
      for (int i = 0; i < beeps && i < 5; i++) {
        beep(120);
        delay(80);
      }
    }
  } else if (code == 401) {
    Serial.println("deck says: wrong device key");
  }
  http.end();
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_LED, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  pinMode(PIN_FLASH, INPUT_PULLUP);
  digitalWrite(PIN_BUZZER, LOW);
  led(true);

  Wire.begin(PIN_SDA, PIN_SCL);
  haveMpu = present(MPU_ADDR) && mpuWake();
  havePulse = present(PULSE_ADDR) && pulse.begin(Wire, I2C_SPEED_STANDARD);
  if (havePulse) {
    pulse.setup();
    pulse.setPulseAmplitudeRed(0x0A);
    pulse.setPulseAmplitudeGreen(0);
  }
  Serial.printf("\nMPU6050=%d MAX30102=%d\n", haveMpu, havePulse);

  hubIp.fromString(HUB_HOST);
  WiFi.hostname("hemoscan-sensors");
  wm.setConfigPortalBlocking(false);
  wm.setConnectTimeout(12);
  wm.setConfigPortalTimeout(180);
  portal = !wm.autoConnect(AP_NAME);
  udp.begin(DISCOVERY_PORT);
  led(false);
  beep(80);
}

void loop() {
  unsigned long now = millis();
  if (portal) {
    wm.process();
    if (WiFi.status() == WL_CONNECTED || !wm.getConfigPortalActive()) portal = false;
    led((now / 150) % 2);  // fast blink: waiting for Wi-Fi setup from a phone
  } else if (now > 60000 && now - lastOk > 60000) {
    ESP.restart();  // no deck for a minute: start over (Wi-Fi, then the setup page)
  }

  if (digitalRead(PIN_FLASH) == LOW) {  // hold FLASH 3 s: Wi-Fi setup again
    if (!flashSince) flashSince = now;
    if (now - flashSince > 3000 && !portal) {
      portal = true;
      wm.startConfigPortal(AP_NAME);
    }
  } else {
    flashSince = 0;
  }

  pollPulse();
  if (haveMpu && now >= nextMpu) {
    nextMpu = now + 40;
    float g;
    if (mpuReadG(g)) {
      lastG = g;
      if (fabs(g - 1.0) > 0.6) shaken = true;
    }
  }

  listenForHub();
  if (now >= nextPost) {
    nextPost = now + 200;
    postToHub();
    if (!portal && WiFi.status() == WL_CONNECTED && millis() - lastOk < 1000 && (now / 1000) % 3 == 0) {
      led(true);  // short blink every ~3 s: talking to the deck
      delay(15);
      led(false);
    }
  }
}
