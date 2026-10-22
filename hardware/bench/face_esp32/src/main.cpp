// HemoScan bench: the face on an ESP32-2432S028 (2.8" screen, touch, speaker, RGB LED).
//
// Two soft, anti-aliased eyes in HemoScan blue on a dark screen, with the state
// of the bench underneath. The eyes blink, glance around, breathe and follow a
// finger, and they show what the CyberDeck is doing:
//   idle (calm blue) · analyzing (focused, eyes up, dots) · done (green, smiling,
//   sparkles) · surprised (yellow, wide: touched or shaken) · pulse (red, beating,
//   a heart) · error (worried brows) · asleep (closed, z) · offline (grey, "?")
// Below: SMEAR, SENSORS and NETWORK tiles, ANALYZE and INFO buttons. INFO opens a
// page with every detail and BEEP / WI-FI / BACK buttons.
//
// A network task on the other core posts to the deck every half second
// (POST /api/bench/device), so the animation never waits for Wi-Fi.
// Wi-Fi is set from a phone: join "HemoScan-Face". The setup page closes by itself
// after 3 minutes; a minute without the deck restarts the board.

#include <Arduino.h>
#include <initializer_list>
#include <ArduinoJson.h>
#include <HTTPClient.h>
#include <SPI.h>
#include <TFT_eSPI.h>
#include <WiFi.h>
#include <WiFiManager.h>
#include <WiFiUdp.h>
#include <XPT2046_Touchscreen.h>

#include "fonts.h"
#include "secrets.h"

#define FW_VERSION "face-2.0"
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

// ---------------------------------------------------------------- HemoScan palette (the site's tokens)
struct Rgb { float r, g, b; };
const Rgb C_BG = {17, 17, 17}, C_BLUE = {43, 127, 255}, C_GREEN = {63, 185, 80}, C_YELLOW = {255, 211, 61},
          C_RED = {248, 81, 73}, C_GREY = {110, 116, 130}, C_WORRY = {116, 146, 204}, C_WHITE = {255, 255, 255};
uint16_t BG, CARD, LINE, BONE, FOG, SMOKE, BLUE, GREEN, YELLOW, RED;

TFT_eSPI tft;
TFT_eSprite faceSpr = TFT_eSprite(&tft);  // the face
XPT2046_Touchscreen ts(PIN_T_CS, PIN_T_IRQ);
WiFiManager wm;

// ---------------------------------------------------------------- layout
const int FX = 20, FY = 22, FW = 280, FH = 124;   // face sprite
const int EYE_DX = 62, EYE_CY = 64;               // eye centres in the sprite
const int EYE_W = 78, EYE_H = 90;
const int TILE_Y = 150, TILE_H = 48, BTN_Y = 204, BTN_H = 32;
struct Rect { int x, y, w, h; bool hit(int px, int py) const { return px >= x && px < x + w && py >= y && py < y + h; } };
const Rect TILES[3] = {{6, TILE_Y, 100, TILE_H}, {110, TILE_Y, 100, TILE_H}, {214, TILE_Y, 100, TILE_H}};
const Rect B_ANALYZE = {6, BTN_Y, 204, BTN_H}, B_INFO = {214, BTN_Y, 100, BTN_H};
const Rect P_BTN[4] = {{6, 204, 74, 32}, {84, 204, 74, 32}, {162, 204, 74, 32}, {240, 204, 74, 32}};

// ---------------------------------------------------------------- what the deck says (network task writes)
struct Deck {
  char mood[12] = "offline";
  char reason[10] = "";
  char error[32] = "";
  char analysis[10] = "idle";
  char source[8] = "";
  bool sensors = false, busy = false, result = false, keyBad = false, mpu = false, pulse = false, finger = false;
  int rbc = 0, wbc = 0, plt = 0, bpm = 0;
  float seconds = 0, g = 0;
  unsigned long lastOk = 0;
};
Deck deckShared;
SemaphoreHandle_t deckLock;
volatile bool wantAnalyze = false, wantPoke = false, wantBeep = false, portal = false;
IPAddress hubIp;
uint16_t hubPort = HUB_PORT;

// ---------------------------------------------------------------- the eyes
enum Shape { OPEN, HAPPY, CLOSED };
struct Pose {
  float lookX, lookY, scale, open, brow, raise;  // brow: >0 worried, <0 focused; raise: surprised
  Rgb color;
};
Pose cur = {0, 0, 1, 0, 0, 0, C_GREY};  // starts with closed eyes: it wakes up
Shape shape = OPEN, wantShape = OPEN;
float blinkAmt = 0;
unsigned long blinkUntil = 0, nextBlink = 2000, nextGlance = 1500, lastTouch = 0, lastEvent = 0, bootAt = 0;
float glanceX = 0, glanceY = 0, trackX = 0, trackY = 0;
bool touching = false, onButton = false, infoPage = false;
unsigned long touchStart = 0, pokeUntil = 0, pressedUntil = 0, infoSince = 0;
int pressedBtn = -1;  // 0 analyze, 1 info, 10.. page buttons
String lastMood = "", barKey = "", tileKey[3], btnKey = "", pageKey[12];

// ---------------------------------------------------------------- sound: a tiny non-blocking sequencer
struct Note { uint16_t f, ms; };
Note seq[6];
int seqLen = 0, seqIdx = 0;
unsigned long seqNext = 0;
bool toneOn = false;

void play(std::initializer_list<Note> notes) {
  seqLen = 0;
  for (auto n : notes)
    if (seqLen < 6) seq[seqLen++] = n;
  seqIdx = 0;
  seqNext = 0;
}

void tickSound(unsigned long now) {
  if (now < seqNext) return;
  if (seqIdx < seqLen) {
    ledcWriteTone(0, seq[seqIdx].f);
    toneOn = seq[seqIdx].f > 0;
    seqNext = now + seq[seqIdx].ms;
    seqIdx++;
  } else if (toneOn) {
    ledcWriteTone(0, 0);
    toneOn = false;
  }
}

void setLed(bool r, bool g, bool b) {
  digitalWrite(PIN_LED_R, r ? LOW : HIGH);
  digitalWrite(PIN_LED_G, g ? LOW : HIGH);
  digitalWrite(PIN_LED_B, b ? LOW : HIGH);
}

// ---------------------------------------------------------------- network task (core 0)
void readDeck(Deck &d) {
  xSemaphoreTake(deckLock, portMAX_DELAY);
  d = deckShared;
  xSemaphoreGive(deckLock);
}

// The deck may answer from several addresses; only one in our own subnet is reachable.
bool sameSubnet(IPAddress a) {
  IPAddress me = WiFi.localIP(), mask = WiFi.subnetMask();
  for (int i = 0; i < 4; i++)
    if ((a[i] & mask[i]) != (me[i] & mask[i])) return false;
  return true;
}

void listenForHub(WiFiUDP &udp) {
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

void postToDeck() {
  bool analyze = wantAnalyze, poke = wantPoke, beep = wantBeep;
  JsonDocument out;
  out["device_id"] = DEVICE_ID;
  out["kind"] = "face";
  out["fw"] = FW_VERSION;
  out["rssi"] = WiFi.RSSI();
  out["uptime_s"] = millis() / 1000;
  JsonArray ev = out["events"].to<JsonArray>();
  if (analyze) ev.add("analyze");
  if (poke) ev.add("poke");
  if (beep) ev.add("beep");
  String body;
  serializeJson(out, body);

  HTTPClient http;
  http.begin("http://" + hubIp.toString() + ":" + String(hubPort) + "/api/bench/device");
  http.setTimeout(900);
  http.addHeader("Content-Type", "application/json");
  http.addHeader("X-Device-Key", DEVICE_KEY);
  int code = http.POST(body);
  if (code == 200) {
    JsonDocument in;
    if (!deserializeJson(in, http.getString())) {
      JsonObject f = in["face"];
      Deck d;
      strlcpy(d.mood, f["mood"] | "idle", sizeof(d.mood));
      strlcpy(d.reason, f["reason"] | "", sizeof(d.reason));
      strlcpy(d.error, f["error"] | "", sizeof(d.error));
      strlcpy(d.analysis, f["analysis"] | "idle", sizeof(d.analysis));
      strlcpy(d.source, f["source"] | "", sizeof(d.source));
      d.sensors = f["sensors_online"] | false;
      d.busy = f["busy"] | false;
      d.mpu = f["has_mpu"] | false;
      d.pulse = f["has_pulse"] | false;
      d.finger = f["finger"] | false;
      d.g = f["g"] | 0.0f;
      d.result = !f["rbc"].isNull();
      d.rbc = f["rbc"] | 0;
      d.wbc = f["wbc"] | 0;
      d.plt = f["plt"] | 0;
      d.bpm = f["bpm"] | 0;
      d.seconds = f["seconds"] | 0.0f;
      d.lastOk = millis();
      xSemaphoreTake(deckLock, portMAX_DELAY);
      deckShared = d;
      xSemaphoreGive(deckLock);
      if (analyze) wantAnalyze = false;
      if (poke) wantPoke = false;
      if (beep) wantBeep = false;
    }
  } else if (code == 401) {
    xSemaphoreTake(deckLock, portMAX_DELAY);
    deckShared.keyBad = true;
    xSemaphoreGive(deckLock);
  }
  http.end();
}

void netTask(void *) {
  WiFiUDP udp;
  bool listening = false;
  for (;;) {
    if (WiFi.status() == WL_CONNECTED) {
      if (!listening) listening = udp.begin(DISCOVERY_PORT);
      listenForHub(udp);
      postToDeck();
    } else if (listening) {
      udp.stop();
      listening = false;
    }
    vTaskDelay(pdMS_TO_TICKS(wantAnalyze || wantPoke || wantBeep ? 40 : 450));
  }
}

// ---------------------------------------------------------------- colour helpers
uint16_t c565(const Rgb &c) {
  return tft.color565((uint8_t)constrain(c.r, 0.0f, 255.0f), (uint8_t)constrain(c.g, 0.0f, 255.0f),
                      (uint8_t)constrain(c.b, 0.0f, 255.0f));
}
Rgb mix(const Rgb &a, const Rgb &b, float t) { return {a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t}; }
void ease(float &v, float target, float k) { v += (target - v) * k; }
void easeColor(Rgb &c, const Rgb &t, float k) { c = mix(c, t, k); }

// ---------------------------------------------------------------- drawing the eyes (anti-aliased, in a sprite)
void eyePill(float cx, float cy, float w, float h, const Rgb &col) {
  if (h < 7) h = 7;
  int r = (int)(fminf(w, h) / 2.0f);
  uint16_t glow = c565(mix(C_BG, col, 0.16f));
  faceSpr.fillSmoothRoundRect((int)(cx - w / 2 - 6), (int)(cy - h / 2 - 6), (int)w + 12, (int)h + 12, r + 6, glow);
  faceSpr.fillSmoothRoundRect((int)(cx - w / 2), (int)(cy - h / 2), (int)w, (int)h, r, c565(col));
  if (h > 34) {  // two catchlights make it look alive
    faceSpr.fillSmoothCircle((int)(cx - w * 0.2f), (int)(cy - h * 0.22f), (int)(w * 0.1f), c565(mix(col, C_WHITE, 0.8f)));
    faceSpr.fillSmoothCircle((int)(cx - w * 0.02f), (int)(cy - h * 0.33f), (int)(w * 0.045f), c565(mix(col, C_WHITE, 0.6f)));
  }
}

void eyeArc(float cx, float cy, float w, bool up, const Rgb &col) {  // ^ when happy, ‿ when asleep
  float dy = up ? -11 : 8, x0 = cx - w * 0.36f, x1 = cx + w * 0.36f;
  uint16_t c = c565(col);
  faceSpr.drawWideLine(x0, cy + (up ? 7 : -3), cx, cy + dy, 9, c);
  faceSpr.drawWideLine(cx, cy + dy, x1, cy + (up ? 7 : -3), 9, c);
}

void brow(float cx, float top, float w, int side, float worried, float raise, const Rgb &col) {
  // side: -1 left eye, +1 right eye; the inner end is the one nearer the middle
  float inner = cx - side * w * 0.34f, outer = cx + side * w * 0.34f;
  float yInner = top - 9 - raise * 8 - worried * 9 + (worried < 0 ? -worried * 4 : 0);
  float yOuter = top - 9 - raise * 8 + worried * 3;
  faceSpr.drawWideLine(outer, yOuter, inner, yInner, 6, c565(mix(C_BG, col, 0.85f)));
}

void sparkle(float x, float y, float s, const Rgb &col) {
  uint16_t c = c565(col);
  faceSpr.drawWideLine(x - s, y, x + s, y, 3, c);
  faceSpr.drawWideLine(x, y - s, x, y + s, 3, c);
}

void heart(float x, float y, float s, const Rgb &col) {
  uint16_t c = c565(col);
  faceSpr.fillSmoothCircle((int)(x - s * 0.5f), (int)(y - s * 0.2f), (int)(s * 0.55f), c);
  faceSpr.fillSmoothCircle((int)(x + s * 0.5f), (int)(y - s * 0.2f), (int)(s * 0.55f), c);
  faceSpr.fillTriangle((int)(x - s * 1.02f), (int)(y + s * 0.05f), (int)(x + s * 1.02f), (int)(y + s * 0.05f), (int)x,
                  (int)(y + s * 1.15f), c);
}

void drawFace(const String &m, const Deck &d, unsigned long now) {
  faceSpr.fillSprite(BG);
  float lookN = cur.lookX / 18.0f;
  float open = cur.open * (1.0f - 0.94f * blinkAmt);
  for (int side = -1; side <= 1; side += 2) {
    float cx = FW / 2 + side * EYE_DX + cur.lookX;
    float cy = EYE_CY + cur.lookY;
    float w = EYE_W * cur.scale * (1.0f + side * 0.06f * lookN);  // the eye on the side it looks is nearer
    float h = EYE_H * cur.scale * open;
    if (shape == HAPPY) eyeArc(cx, cy, w, true, cur.color);
    else if (shape == CLOSED) eyeArc(cx, cy + 6, w * 0.9f, false, mix(C_BG, cur.color, 0.75f));
    else eyePill(cx, cy, w, h, cur.color);
    if (fabsf(cur.brow) > 0.08f || cur.raise > 0.08f)
      brow(cx, cy - EYE_H * cur.scale / 2, w, side, cur.brow, cur.raise, cur.color);
  }

  // a little life around the eyes
  float rx = FW / 2 + EYE_DX + EYE_W / 2 + 14 + cur.lookX;
  if (m == "thinking") {
    for (int i = 0; i < 3; i++) {
      float on = 0.5f + 0.5f * sinf(now / 180.0f - i * 1.1f);
      faceSpr.fillSmoothCircle((int)(rx + i * 11), 16, 4, c565(mix(C_BG, C_BLUE, 0.35f + 0.65f * on)));
    }
  } else if (m == "happy" || m == "hello") {
    const float px[3] = {28, FW - 30, FW / 2.0f}, py[3] = {22, 30, 112};
    for (int i = 0; i < 3; i++) {
      float tw = 0.5f + 0.5f * sinf(now / 260.0f + i * 2.1f);
      sparkle(px[i], py[i], 3 + 4 * tw, mix(C_BG, m == "happy" ? C_GREEN : C_BLUE, 0.3f + 0.7f * tw));
    }
  } else if (m == "pulse") {
    int period = d.bpm > 30 ? 60000 / d.bpm : 1000;
    float ph = (now % period) / (float)period;
    heart(FW / 2.0f, 20, 8 + 4 * expf(-6.0f * ph), C_RED);
  } else if (m == "sleepy") {
    for (int i = 0; i < 2; i++) {
      float t = fmodf(now / 2600.0f + i * 0.5f, 1.0f);
      float x = rx - 4 + t * 16, y = 40 - t * 34, s = 4 + i * 2 + t * 3;
      uint16_t c = c565(mix(C_BG, C_GREY, 1.0f - t));
      faceSpr.drawWideLine(x - s, y - s, x + s, y - s, 2.5f, c);
      faceSpr.drawWideLine(x + s, y - s, x - s, y + s, 2.5f, c);
      faceSpr.drawWideLine(x - s, y + s, x + s, y + s, 2.5f, c);
    }
  } else if (m == "offline" || m == "nowifi") {
    faceSpr.loadFont(F_BIG);
    faceSpr.setTextDatum(MC_DATUM);
    faceSpr.setTextColor(c565(mix(C_BG, C_GREY, 0.6f + 0.4f * sinf(now / 500.0f))), BG);
    faceSpr.drawString("?", (int)rx + 6, 22);
    faceSpr.unloadFont();
  }
  faceSpr.pushSprite(FX, FY);
}

// ---------------------------------------------------------------- text, tiles, buttons (drawn on the screen, only when they change)
void text(const uint8_t *font, const String &t, int x, int y, uint16_t fg, uint16_t bg, uint8_t datum = TL_DATUM) {
  tft.loadFont(font);
  tft.setTextDatum(datum);
  tft.setTextColor(fg, bg);
  tft.drawString(t, x, y);
  tft.unloadFont();
}

void drawTile(int i, const String &label, const String &value, const String &sub, uint16_t accent) {
  String key = label + "|" + value + "|" + sub + "|" + String(accent);
  if (key == tileKey[i]) return;
  tileKey[i] = key;
  const Rect &r = TILES[i];
  tft.fillRect(r.x, r.y, r.w, r.h, BG);
  tft.fillSmoothRoundRect(r.x, r.y, r.w, r.h, 10, CARD, BG);
  tft.fillSmoothCircle(r.x + 10, r.y + 10, 3, accent, CARD);
  text(F_LABEL, label, r.x + 18, r.y + 6, FOG, CARD);
  text(F_MED, value, r.x + 9, r.y + 17, BONE, CARD);
  text(F_SMALL, sub, r.x + 9, r.y + 33, FOG, CARD);
}

void drawButton(const Rect &r, const String &label, bool primary, bool pressed, bool disabled) {
  uint16_t fill = disabled ? LINE : primary ? (pressed ? c565(mix(C_BLUE, C_WHITE, 0.35f)) : BLUE) : (pressed ? LINE : CARD);
  tft.fillRect(r.x, r.y, r.w, r.h, BG);
  tft.fillSmoothRoundRect(r.x, r.y, r.w, r.h, r.h / 2, fill, BG);
  text(F_MED, label, r.x + r.w / 2, r.y + r.h / 2 + 1, disabled ? SMOKE : BONE, fill, MC_DATUM);
}

void drawBar(bool deckOk, bool wifiOk, int rssi) {
  bool inPortal = portal;
  int bars = !wifiOk ? 0 : rssi > -60 ? 3 : rssi > -72 ? 2 : 1;
  String key = String(deckOk) + String(bars) + String(inPortal) + String(infoPage);
  if (key == barKey) return;
  barKey = key;
  tft.fillRect(0, 0, 320, 21, BG);
  text(F_MED, infoPage ? "HemoScan  status" : "HemoScan", 10, 3, BONE, BG);
  // deck link
  uint16_t dot = deckOk ? GREEN : wifiOk ? YELLOW : SMOKE;
  text(F_LABEL, inPortal ? "WI-FI SETUP" : deckOk ? "DECK" : wifiOk ? "NO DECK" : "NO WI-FI", 264, 6, FOG, BG, TR_DATUM);
  tft.fillSmoothCircle(271, 10, 4, dot, BG);
  // wi-fi bars
  for (int i = 0; i < 3; i++) {
    int h = 4 + i * 3;
    tft.fillSmoothRoundRect(286 + i * 8, 16 - h, 5, h, 1, i < bars ? BONE : LINE, BG);
  }
  tft.drawFastHLine(0, 21, 320, LINE);
}

String smearValue(const Deck &d, String &sub, uint16_t &accent, unsigned long now) {
  String a = d.analysis;
  if (a == "running") {
    accent = BLUE;
    sub = String("detector 2.1.0") + String("...").substring(0, (now / 400) % 4);
    return "ANALYZING";
  }
  if (a == "done") {
    accent = GREEN;
    sub = String("WBC ") + d.wbc + " · PLT " + d.plt;
    return String("RBC ") + d.rbc;
  }
  if (a == "error") {
    accent = RED;
    String e = d.error;
    sub = e == "camera_not_found" ? "no camera" : e == "no_samples" ? "no samples" : "failed";
    return "ERROR";
  }
  accent = SMOKE;
  sub = "press ANALYZE";
  return "READY";
}

void drawMain(const Deck &d, bool deckOk, unsigned long now) {
  String sub;
  uint16_t accent;
  String v = deckOk ? smearValue(d, sub, accent, now) : String("--");
  if (!deckOk) {
    sub = "no deck";
    accent = SMOKE;
  }
  drawTile(0, "SMEAR", v, sub, accent);

  if (!deckOk || !d.sensors) {
    drawTile(1, "SENSORS", "OFFLINE", "node not seen", SMOKE);
  } else if (d.finger && d.bpm) {
    drawTile(1, "SENSORS", String(d.bpm) + " BPM", "pulse demo", RED);
  } else {
    String s = String("MPU ") + (d.mpu ? "on" : "--") + " · HR " + (d.pulse ? "on" : "--");
    drawTile(1, "SENSORS", "ONLINE", s, GREEN);
  }

  bool wifiOk = WiFi.status() == WL_CONNECTED;
  if (portal) drawTile(2, "NETWORK", "SETUP", AP_NAME, YELLOW);
  else if (!wifiOk) drawTile(2, "NETWORK", "NO WI-FI", "hold 3 s: setup", RED);
  else drawTile(2, "NETWORK", WiFi.localIP().toString(), String(WiFi.RSSI()) + " dBm", deckOk ? GREEN : YELLOW);

  bool busy = d.busy || String(d.analysis) == "running";
  String key = String(busy) + String(deckOk) + String(pressedBtn) + String(now < pressedUntil);
  if (key != btnKey) {
    btnKey = key;
    bool p = now < pressedUntil;
    drawButton(B_ANALYZE, busy ? "ANALYZING..." : "ANALYZE", true, p && pressedBtn == 0, busy || !deckOk);
    drawButton(B_INFO, "INFO", false, p && pressedBtn == 1, false);
  }
}

void pageRow(int i, int y, const String &label, const String &value) {
  String key = label + "|" + value;
  if (key == pageKey[i]) return;
  pageKey[i] = key;
  tft.fillRect(0, y, 320, 15, BG);
  text(F_SMALL, label, 14, y, FOG, BG);
  text(F_SMALL, value, 110, y, BONE, BG);
}

void drawInfo(const Deck &d, bool deckOk, unsigned long now) {
  bool wifiOk = WiFi.status() == WL_CONNECTED;
  String a = d.analysis;
  String smear = "ready", counts = "--", frame = "--", mpu = "not connected", hr = "not connected";
  if (a == "running") smear = "analyzing...";
  else if (a == "done") smear = String("done in ") + String(d.seconds, 1) + " s";
  else if (a == "error") smear = String("error: ") + d.error;
  if (d.result) {
    counts = String("RBC ") + d.rbc + "   WBC " + d.wbc + "   PLT " + d.plt;
    frame = String(d.source) == "camera" ? "microscope camera" : "stored sample";
  }
  if (d.mpu) mpu = String("yes · ") + String(d.g, 2) + " g";
  if (d.pulse) hr = !d.finger ? String("no finger") : d.bpm ? String(d.bpm) + " bpm" : String("measuring...");
  String wifi = "not connected";
  if (wifiOk) wifi = WiFi.SSID() + "  " + String(WiFi.RSSI()) + " dBm";
  else if (portal) wifi = "setup: " AP_NAME;
  String node = !deckOk ? "unknown" : d.sensors ? "node online" : "node offline";
  pageRow(0, 28, "SMEAR", smear);
  pageRow(1, 43, "counts", counts);
  pageRow(2, 58, "frame", frame);
  pageRow(3, 78, "SENSORS", node);
  pageRow(4, 93, "MPU6050", mpu);
  pageRow(5, 108, "MAX30102", hr);
  pageRow(6, 128, "Wi-Fi", wifi);
  pageRow(7, 143, "this face", wifiOk ? WiFi.localIP().toString() : String("--"));
  pageRow(8, 158, "deck", hubIp.toString() + ":" + String(hubPort) + (deckOk ? "  online" : "  offline"));
  pageRow(9, 178, "firmware", String(FW_VERSION) + "  up " + String(now / 60000) + " min");

  bool busy = d.busy || a == "running";
  String key = String(busy) + String(deckOk) + String(pressedBtn) + String(now < pressedUntil) + "p";
  if (key != btnKey) {
    btnKey = key;
    bool p = now < pressedUntil;
    drawButton(P_BTN[0], "ANALYZE", true, p && pressedBtn == 10, busy || !deckOk);
    drawButton(P_BTN[1], "BEEP", false, p && pressedBtn == 11, !deckOk);
    drawButton(P_BTN[2], "WI-FI", false, p && pressedBtn == 12, false);
    drawButton(P_BTN[3], "BACK", false, p && pressedBtn == 13, false);
  }
}

void showPage(bool info) {
  infoPage = info;
  infoSince = millis();
  tft.fillRect(0, 22, 320, 218, BG);
  barKey = btnKey = "";
  for (auto &k : tileKey) k = "";
  for (auto &k : pageKey) k = "";
}

// ---------------------------------------------------------------- moods
String chooseMood(const Deck &d, unsigned long now, bool wifiOk, bool deckOk) {
  if (now - bootAt < 2600) return "hello";
  if (portal || !wifiOk) return "nowifi";
  if (!deckOk || d.keyBad) return "offline";
  if (touching && !onButton && now - touchStart > 250) return "track";
  if (now < pokeUntil) return "poke";
  String m = d.mood;
  if (m == "idle" && now - lastEvent > 45000 && now - lastTouch > 45000) return "sleepy";
  return m;
}

Pose targetPose(const String &m, const Deck &d, unsigned long now, Shape &want) {
  Pose p = {glanceX, glanceY, 1.0f + 0.018f * sinf(now / 700.0f), 1, 0, 0, C_BLUE};  // calm and breathing
  want = OPEN;
  if (m == "track") {
    p.lookX = trackX;
    p.lookY = trackY;
    p.scale = 1.05f;
  } else if (m == "thinking") {
    p.lookX = 12 + 3 * sinf(now / 420.0f);
    p.lookY = -8;
    p.open = 0.62f;
    p.brow = -0.7f;
  } else if (m == "happy") {
    p.color = C_GREEN;
    p.lookX = 0;
    p.lookY = -2 + 3 * sinf(now / 240.0f);
    want = HAPPY;
  } else if (m == "hello") {
    p.lookX = 0;
    p.lookY = -2 + 3 * sinf(now / 240.0f);
    want = now - bootAt > 900 ? HAPPY : OPEN;
  } else if (m == "surprised" || m == "poke") {
    p.color = C_YELLOW;
    p.lookX = 0;
    p.lookY = -3;
    p.scale = 1.18f;
    p.raise = 1;
  } else if (m == "pulse") {
    p.color = C_RED;
    int period = d.bpm > 30 ? 60000 / d.bpm : 1000;
    float ph = (now % period) / (float)period;
    p.scale = 1.0f + 0.08f * expf(-6.0f * ph);
    p.lookX = 0;
  } else if (m == "sad") {
    p.color = C_WORRY;
    p.lookX *= 0.3f;
    p.lookY = 8;
    p.open = 0.8f;
    p.brow = 1;
  } else if (m == "sleepy") {
    p.color = C_GREY;
    p.lookX = 0;
    p.lookY = 6;
    want = CLOSED;
  } else if (m == "offline" || m == "nowifi") {
    p.color = C_GREY;
    p.lookY = 4;
    p.open = 0.45f;
    p.brow = 0.45f;
  }
  return p;
}

void onMoodChange(const String &to) {
  lastEvent = millis();
  if (to == "thinking") play({{880, 60}, {0, 40}, {1175, 70}});
  else if (to == "happy") play({{784, 90}, {988, 90}, {1319, 160}});
  else if (to == "sad") play({{660, 140}, {494, 220}});
  else if (to == "surprised") play({{700, 40}, {1400, 90}});
  else if (to == "pulse") play({{988, 50}});
  else if (to == "hello") play({{659, 90}, {880, 90}, {1319, 150}});
}

// ---------------------------------------------------------------- touch
void press(int btn, unsigned long now) {
  pressedBtn = btn;
  pressedUntil = now + 260;
  play({{1047, 50}});
}

void handleTouch(unsigned long now, bool busy, bool deckOk) {
  bool down = ts.tirqTouched() && ts.touched();
  if (!down) {
    touching = false;
    return;
  }
  TS_Point p = ts.getPoint();
  int x = constrain(map(p.x, 200, 3700, 0, 320), 0, 319);
  int y = constrain(map(p.y, 240, 3800, 0, 240), 0, 239);
  lastTouch = now;
  if (!touching) {  // finger just landed
    touching = true;
    touchStart = now;
    onButton = y >= TILE_Y;
    if (infoPage) {
      for (int i = 0; i < 4; i++) {
        if (!P_BTN[i].hit(x, y)) continue;
        press(10 + i, now);
        if (i == 0 && !busy && deckOk) wantAnalyze = true;
        if (i == 1 && deckOk) wantBeep = true;
        if (i == 2 && !portal) {
          portal = true;
          wm.startConfigPortal(AP_NAME);  // non-blocking: wm.process() runs it
        }
        if (i == 3) showPage(false);
      }
      return;
    }
    if (B_ANALYZE.hit(x, y)) {
      press(0, now);
      if (!busy && deckOk) wantAnalyze = true;
    } else if (B_INFO.hit(x, y)) {
      press(1, now);
      showPage(true);
    } else if (!onButton) {
      wantPoke = true;
      pokeUntil = now + 450;
      play({{1200, 40}, {1600, 50}});
    }
  }
  if (!onButton && !infoPage) {  // the eyes follow the finger
    trackX = (x - 160) / 160.0f * 20;
    trackY = (y - (FY + EYE_CY)) / 100.0f * 14;
  }
  if (!infoPage && !onButton && now - touchStart > 3000 && !portal) {
    portal = true;
    wm.startConfigPortal(AP_NAME);
  }
}

// ---------------------------------------------------------------- setup and loop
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
  BG = c565(C_BG);
  CARD = tft.color565(31, 31, 31);
  LINE = tft.color565(50, 50, 50);
  BONE = tft.color565(238, 238, 238);
  FOG = tft.color565(164, 161, 155);
  SMOKE = tft.color565(94, 93, 89);
  BLUE = c565(C_BLUE);
  GREEN = c565(C_GREEN);
  YELLOW = c565(C_YELLOW);
  RED = c565(C_RED);
  tft.fillScreen(BG);

  SPI.begin(PIN_T_CLK, PIN_T_MISO, PIN_T_MOSI, PIN_T_CS);  // touch: its own bus
  ts.begin();
  ts.setRotation(1);
  faceSpr.setColorDepth(16);
  faceSpr.createSprite(FW, FH);

  deckLock = xSemaphoreCreateMutex();
  hubIp.fromString(HUB_HOST);
  bootAt = millis();
  WiFi.setHostname("hemoscan-face");
  wm.setConfigPortalBlocking(false);
  wm.setConnectTimeout(12);
  wm.setConfigPortalTimeout(180);
  wm.setDebugOutput(false);
  portal = !wm.autoConnect(AP_NAME);
  xTaskCreatePinnedToCore(netTask, "deck", 12288, nullptr, 1, nullptr, 0);
  randomSeed(micros());
}

void loop() {
  unsigned long now = millis();
  if (portal) {
    wm.process();
    if (WiFi.status() == WL_CONNECTED || !wm.getConfigPortalActive()) portal = false;
  }
  Deck d;
  readDeck(d);
  bool wifiOk = WiFi.status() == WL_CONNECTED;
  bool deckOk = wifiOk && d.lastOk && now - d.lastOk < 4000;
  if (!portal && now > 60000 && now - d.lastOk > 60000) ESP.restart();  // start over: Wi-Fi, then setup
  if (infoPage && now - infoSince > 30000 && now - lastTouch > 30000) showPage(false);

  bool busy = d.busy || String(d.analysis) == "running";
  handleTouch(now, busy, deckOk);
  String mood = chooseMood(d, now, wifiOk, deckOk);
  if (mood != lastMood) {
    onMoodChange(mood);
    lastMood = mood;
  }

  if (now >= nextGlance) {  // idle life: glances and blinks
    bool center = random(10) < 3;
    glanceX = center ? 0 : random(-14, 15);
    glanceY = center ? 0 : random(-8, 9);
    nextGlance = now + random(1200, 3600);
  }
  if (now >= nextBlink && shape == OPEN) {
    blinkUntil = now + 110;
    nextBlink = now + (random(10) < 2 ? 260 : random(2400, 5200));  // sometimes a double blink
  }
  ease(blinkAmt, now < blinkUntil ? 1.0f : 0.0f, 0.55f);

  Pose t = targetPose(mood, d, now, wantShape);
  if (wantShape != shape) {  // change shape behind a quick blink
    t.open = 0;
    if (cur.open < 0.15f) shape = wantShape;
  }
  bool quick = mood == "poke" || mood == "surprised";
  float k = quick ? 0.4f : 0.2f, kl = mood == "track" ? 0.35f : k;
  ease(cur.lookX, t.lookX, kl);
  ease(cur.lookY, t.lookY, kl);
  ease(cur.scale, t.scale, mood == "pulse" ? 0.5f : k);
  ease(cur.open, t.open, wantShape != shape ? 0.45f : 0.2f);
  ease(cur.brow, t.brow, 0.15f);
  ease(cur.raise, t.raise, 0.25f);
  easeColor(cur.color, t.color, 0.15f);

  static unsigned long lastFrame = 0;
  if (now - lastFrame >= 33) {
    lastFrame = now;
    drawBar(deckOk, wifiOk, WiFi.RSSI());
    if (infoPage) {
      drawInfo(d, deckOk, now);
    } else {
      drawFace(mood, d, now);
      drawMain(d, deckOk, now);
    }
    bool beat = d.bpm > 30 && (now % (60000UL / d.bpm)) < 200;
    if (mood == "thinking") setLed(false, false, true);
    else if (mood == "happy") setLed(false, true, false);
    else if (mood == "surprised" || mood == "poke") setLed(true, true, false);
    else if (mood == "pulse") setLed(beat, false, false);
    else if (mood == "sad" || mood == "offline" || mood == "nowifi") setLed((now / 800) % 2, false, false);
    else setLed(false, deckOk, false);
  }
  tickSound(now);
}
