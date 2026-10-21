// HemoScan bench: the face on an ESP32-2432S028 (2.8" screen, touch, speaker, RGB LED).
//
// Every half second the face posts to the CyberDeck (POST /api/bench/device) and
// gets back a mood and two lines of text:
//   idle (cyan, looks around) · thinking (analysis running) · happy (analysis done)
//   surprised (shaken or touched) · pulse (finger on the sensor) · sad (analysis failed)
// Without the deck the eyes go grey and sleepy.
//
// Touch: the ANALYZE button asks the deck to analyse a frame; anywhere else
// pokes the face (it is surprised and the sensor node beeps). Hold 3 s: Wi-Fi setup.
// Wi-Fi is set from a phone: join "HemoScan-Face", the setup page opens. It closes
// by itself after 3 minutes; a minute without the deck restarts the board.

#include <Arduino.h>
#include <ArduinoJson.h>
#include <HTTPClient.h>
#include <SPI.h>
#include <TFT_eSPI.h>
#include <WiFi.h>
#include <WiFiManager.h>
#include <WiFiUdp.h>
#include <XPT2046_Touchscreen.h>

#include "secrets.h"

#define FW_VERSION "face-1.0"
#define DEVICE_ID "face-esp32"
#define AP_NAME "HemoScan-Face"
#define DISCOVERY_PORT 48765

#define INVERT_COLORS 0
#define PIN_SPEAKER 26
#define PIN_LED_R 4  // the LED lights on LOW
#define PIN_LED_G 16
#define PIN_LED_B 17
#define PIN_T_CS 33
#define PIN_T_IRQ 36
#define PIN_T_CLK 25
#define PIN_T_MOSI 32
#define PIN_T_MISO 39

TFT_eSPI tft;
TFT_eSprite eye = TFT_eSprite(&tft);
XPT2046_Touchscreen ts(PIN_T_CS, PIN_T_IRQ);
WiFiManager wm;
WiFiUDP udp;

const int SW = 150, SH = 150;          // one eye
const int PANEL_Y = 162;               // text panel and button below the eyes
const int BTN_X = 222, BTN_Y = 170, BTN_W = 92, BTN_H = 62;

IPAddress hubIp;
uint16_t hubPort = HUB_PORT;
String mood = "offline", line1 = "HemoScan", line2 = "", linkText = "";
String shownLine1, shownLine2, shownLink;
int bpm = 0;
unsigned long lastOk = 0, nextPost = 0, lastDraw = 0, localSurpriseUntil = 0;
unsigned long nextBlink = 3000, blinkUntil = 0, nextLook = 2000, touchStart = 0, lastTouch = 0;
int lookX = 0, lookY = 0;
bool portal = false, buttonDown = false;
String events[4];
int nEvents = 0;

void setLed(bool r, bool g, bool b) {
  digitalWrite(PIN_LED_R, r ? LOW : HIGH);
  digitalWrite(PIN_LED_G, g ? LOW : HIGH);
  digitalWrite(PIN_LED_B, b ? LOW : HIGH);
}

void beep(int freq, int ms) {
  ledcWriteTone(0, freq);
  delay(ms);
  ledcWriteTone(0, 0);
}

void addEvent(const char *e) {
  if (nEvents < 4) events[nEvents++] = e;
}

// ------------------------------------------------------------ drawing
void drawEye(int px, int py, int lx, int ly, int w, int h, uint16_t col) {
  if (h < 8) h = 8;
  int r = min(w, h) / 2;
  int cx = SW / 2 + lx, cy = SH / 2 + ly;
  eye.fillSprite(TFT_BLACK);
  eye.fillRoundRect(cx - w / 2, cy - h / 2, w, h, r, col);
  if (h > 40) eye.fillCircle(cx - w / 5, cy - h / 5, 10, TFT_WHITE);
  eye.pushSprite(px, py);
}

void drawButton(bool pressed) {
  uint16_t fill = pressed ? TFT_WHITE : TFT_NAVY;
  tft.fillRoundRect(BTN_X, BTN_Y, BTN_W, BTN_H, 10, fill);
  tft.drawRoundRect(BTN_X, BTN_Y, BTN_W, BTN_H, 10, TFT_CYAN);
  tft.setTextColor(pressed ? TFT_NAVY : TFT_WHITE, fill);
  tft.drawCentreString("ANALYZE", BTN_X + BTN_W / 2, BTN_Y + BTN_H / 2 - 8, 2);
}

void drawPanelText() {
  if (line1 == shownLine1 && line2 == shownLine2 && linkText == shownLink) return;
  tft.fillRect(0, PANEL_Y, BTN_X - 4, 240 - PANEL_Y, TFT_BLACK);
  tft.setTextColor(TFT_WHITE, TFT_BLACK);
  tft.drawString(line1, 8, PANEL_Y + 8, 2);
  tft.setTextColor(TFT_CYAN, TFT_BLACK);
  tft.drawString(line2, 8, PANEL_Y + 32, 2);
  tft.setTextColor(TFT_DARKGREY, TFT_BLACK);
  tft.drawString(linkText, 8, PANEL_Y + 56, 1);
  shownLine1 = line1;
  shownLine2 = line2;
  shownLink = linkText;
}

void drawFace(unsigned long now) {
  String m = now < localSurpriseUntil ? String("surprised") : mood;
  uint16_t col = TFT_CYAN;
  int w = 104, h = 124, open = 100, lx = 0, ly = 0;
  bool blink = now < blinkUntil;
  if (m == "idle") {
    lx = lookX;
    ly = lookY;
    if (blink) open = 6;
  } else if (m == "thinking") {
    col = TFT_VIOLET;
    open = 70;
    lx = -12 + (int)(4 * sin(now / 300.0));
    ly = -10;
  } else if (m == "happy") {
    col = TFT_GREEN;
    w = 112;
    open = 55;
    ly = -6;
  } else if (m == "surprised") {
    col = TFT_YELLOW;
    w = 124;
    h = 140;
  } else if (m == "pulse") {
    col = TFT_RED;
    int period = bpm > 30 ? 60000 / bpm : 1000;
    float phase = (now % period) / (float)period;  // 0 right after a beat
    float s = 1.0 - 0.10 * (1.0 - phase);
    w = (int)(104 * s);
    h = (int)(124 * s);
  } else if (m == "sad") {
    col = TFT_SKYBLUE;
    open = 60;
    ly = 12;
  } else {  // offline or Wi-Fi setup
    col = TFT_DARKGREY;
    open = blink ? 6 : 30;
  }
  int eh = h * open / 100;
  drawEye(10, 8, lx, ly, w, eh, col);
  drawEye(160, 8, lx, ly, w, eh, col);
}

// ------------------------------------------------------------ network
void listenForHub() {
  int n = udp.parsePacket();
  if (n <= 0) return;
  char buf[96];
  int len = udp.read(buf, sizeof(buf) - 1);
  if (len <= 0) return;
  buf[len] = 0;
  JsonDocument d;
  if (deserializeJson(d, buf) || !(d["hemoscan_hub"] | 0)) return;
  hubIp = udp.remoteIP();
  hubPort = d["port"] | HUB_PORT;
}

void postToHub() {
  if (WiFi.status() != WL_CONNECTED) return;
  JsonDocument out;
  out["device_id"] = DEVICE_ID;
  out["kind"] = "face";
  out["fw"] = FW_VERSION;
  out["rssi"] = WiFi.RSSI();
  out["uptime_s"] = millis() / 1000;
  JsonArray ev = out["events"].to<JsonArray>();
  for (int i = 0; i < nEvents; i++) ev.add(events[i]);
  String body;
  serializeJson(out, body);

  HTTPClient http;
  String url = "http://" + hubIp.toString() + ":" + String(hubPort) + "/api/bench/device";
  http.begin(url);
  http.setTimeout(700);
  http.addHeader("Content-Type", "application/json");
  http.addHeader("X-Device-Key", DEVICE_KEY);
  int code = http.POST(body);
  if (code == 200) {
    JsonDocument in;
    if (!deserializeJson(in, http.getString())) {
      mood = (const char *)(in["face"]["mood"] | "idle");
      line1 = (const char *)(in["face"]["line1"] | "HemoScan");
      line2 = (const char *)(in["face"]["line2"] | "");
      bpm = in["face"]["bpm"] | 0;
      lastOk = millis();
      nEvents = 0;
    }
  } else if (code == 401) {
    line1 = "WRONG DEVICE KEY";
  }
  http.end();
}

void updateLink(unsigned long now) {
  if (portal) {
    mood = "offline";
    line1 = "WIFI SETUP";
    line2 = "join " AP_NAME;
    linkText = "then open 192.168.4.1";
  } else if (WiFi.status() != WL_CONNECTED) {
    mood = "offline";
    line1 = "NO WIFI";
    line2 = "hold screen 3 s: setup";
    linkText = "";
  } else if (now - lastOk > 4000) {
    mood = "offline";
    line1 = "NO HUB";
    line2 = "deck " + hubIp.toString() + ":" + String(hubPort);
    linkText = "wifi " + WiFi.SSID();
  } else {
    linkText = "deck " + hubIp.toString() + "  wifi " + WiFi.SSID();
  }
}

// ------------------------------------------------------------ touch
void handleTouch(unsigned long now) {
  bool down = ts.tirqTouched() && ts.touched();
  if (down) {
    TS_Point p = ts.getPoint();
    int x = map(p.x, 200, 3700, 0, 320);
    int y = map(p.y, 240, 3800, 0, 240);
    if (!buttonDown) {
      buttonDown = true;
      touchStart = now;
      if (now - lastTouch > 400) {
        lastTouch = now;
        if (x >= BTN_X - 8 && y >= PANEL_Y) {
          drawButton(true);
          addEvent("analyze");
          beep(1500, 60);
        } else {
          addEvent("poke");
          localSurpriseUntil = now + 1200;
          beep(1200, 60);
        }
        nextPost = 0;  // tell the deck now
      }
    } else if (now - touchStart > 3000 && !portal) {
      portal = true;
      wm.startConfigPortal(AP_NAME);  // non-blocking: wm.process() runs it
    }
  } else if (buttonDown) {
    buttonDown = false;
    drawButton(false);
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_LED_R, OUTPUT);
  pinMode(PIN_LED_G, OUTPUT);
  pinMode(PIN_LED_B, OUTPUT);
  setLed(false, false, true);
  ledcSetup(0, 2000, 8);
  ledcAttachPin(PIN_SPEAKER, 0);
  ledcWriteTone(0, 0);

  tft.init();
  tft.setRotation(1);
  tft.invertDisplay(INVERT_COLORS);
  tft.fillScreen(TFT_BLACK);
  SPI.begin(PIN_T_CLK, PIN_T_MISO, PIN_T_MOSI, PIN_T_CS);  // touch: its own bus
  ts.begin();
  ts.setRotation(1);
  eye.setColorDepth(16);
  eye.createSprite(SW, SH);
  drawButton(false);

  hubIp.fromString(HUB_HOST);
  WiFi.setHostname("hemoscan-face");
  wm.setConfigPortalBlocking(false);
  wm.setConnectTimeout(12);
  wm.setConfigPortalTimeout(180);
  line1 = "CONNECTING WIFI...";
  drawPanelText();
  drawFace(millis());
  portal = !wm.autoConnect(AP_NAME);
  udp.begin(DISCOVERY_PORT);
  randomSeed(micros());
  beep(1500, 60);
}

void loop() {
  unsigned long now = millis();
  if (portal) {
    wm.process();
    if (WiFi.status() == WL_CONNECTED || !wm.getConfigPortalActive()) portal = false;
  } else if (now > 60000 && now - lastOk > 60000) {
    ESP.restart();  // no deck for a minute: start over (Wi-Fi, then the setup page)
  }
  listenForHub();
  handleTouch(now);
  if (now >= nextPost) {
    nextPost = now + 500;
    postToHub();
  }
  updateLink(millis());

  if (now >= nextLook) {
    lookX = (int)random(3) * 14 - 14;
    lookY = (int)random(3) * 8 - 8;
    nextLook = now + random(1500, 3500);
  }
  if (now >= nextBlink) {
    blinkUntil = now + 160;
    nextBlink = now + random(2500, 5500);
  }

  if (now - lastDraw >= 40) {
    lastDraw = now;
    drawFace(now);
    drawPanelText();
    bool online = mood != "offline";
    setLed(mood == "surprised" || mood == "pulse" || mood == "sad", online && mood != "pulse", !online);
  }
}
