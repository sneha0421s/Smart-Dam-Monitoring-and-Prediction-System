
/*
  ==========================================================
  DAMGUARD - SMART DAM MONITORING SYSTEM
  Board: NodeMCU ESP8266
  Firebase ESP8266 Client by Mobizt v4.4.17

  FEATURES:
  1. HC-SR04 ultrasonic sensor
  2. YF-S201 flow sensor
  3. Firebase sensor data upload
  4. Firebase servo control
  5. Firebase buzzer control
  6. Firebase green LED control
  7. Firebase red LED control
  8. Firebase device status upload
  9. Wi-Fi and Firebase connection diagnostics
  10. TinyML Random Forest prediction
  11. Firebase prediction upload
  12. Prediction history upload

  ==========================================================
*/

// ==========================================================
// 1. LIBRARIES
// ==========================================================

#include <ESP8266WiFi.h>
#include <FirebaseESP8266.h>
#include <addons/TokenHelper.h>
#include <Servo.h>
#include <time.h>

// TinyML Random Forest predictor
#include "random_forest_predictor.h"

// ==========================================================
// 2. WIFI CONFIGURATION
// ==========================================================

#define WIFI_SSID       "FireWall"
#define WIFI_PASSWORD   "PIC@12345"

// ==========================================================
// 3. FIREBASE CONFIGURATION
// ==========================================================

#define API_KEY         "AIzaSyAXy8FJy85Ks6iLYTjzjo_ZJvmbop-kMWE"

#define DATABASE_URL \
"https://damguard-9ce2d-default-rtdb.asia-southeast1.firebasedatabase.app"

#define USER_EMAIL      "shresthasneha0421@gmail.com"
#define USER_PASSWORD   "damguard4"

// Firebase objects

FirebaseData fbdo;
FirebaseAuth auth;
FirebaseConfig config;

// ==========================================================
// 4. HARDWARE PINS
// ==========================================================

#define FLOW_PIN       D2
#define TRIG_PIN       D1
#define ECHO_PIN       D5

#define SERVO_PIN      D6
#define BUZZER_PIN     D8
#define GREEN_LED      D7
#define RED_LED        D0

// ==========================================================
// 5. SENSOR CONFIGURATION
// ==========================================================

const float DAM_HEIGHT_CM = 18;

const bool ULTRASONIC_MOUNTED = true;

const float CALIBRATION_FACTOR = 7.5;

// ==========================================================
// 6. TIMING CONFIGURATION
// ==========================================================

const unsigned long SENSOR_INTERVAL = 1000;
const unsigned long UPLOAD_INTERVAL = 2000;
const unsigned long DEVICE_STATUS_INTERVAL = 2000;
const unsigned long COMMAND_INTERVAL = 1500;
const unsigned long WIFI_RETRY_INTERVAL = 10000;
const unsigned long SERIAL_INTERVAL = 2000;

// TinyML and history upload intervals
 
const unsigned long PREDICTION_UPLOAD_INTERVAL = 2000;
const unsigned long HISTORY_UPLOAD_INTERVAL = 10000;

unsigned long previousSensorMillis = 0;
unsigned long previousSerialMillis = 0;
unsigned long previousUploadMillis = 0;
unsigned long previousDeviceStatusMillis = 0;
unsigned long previousCommandMillis = 0;
unsigned long previousWiFiMillis = 0;

unsigned long previousPredictionUploadMillis = 0;
unsigned long previousHistoryUploadMillis = 0;

// ==========================================================
// 7. SENSOR VARIABLES
// ==========================================================

volatile unsigned long pulseCount = 0;

float distanceCm = -1.0;
float upstreamLevelCm = -1.0;
float flowRate = 0.0;

// TinyML previous sensor readings

float previousLevelCm = -1.0;
float previousInflowLpm = 0.0;

bool previousReadingsAvailable = false;

// TinyML prediction

float predictedLevelCm = -1.0;
bool predictionReady = false;

// ==========================================================
// 8. ACTUATOR STATES
// ==========================================================

bool gateOpen = false;
bool buzzerOn = false;
bool greenLedOn = false;
bool redLedOn = false;

Servo gateServo;

// ==========================================================
// 9. FIREBASE DATABASE PATHS
// ==========================================================

const String SENSOR_PATH = "/smart_dam/sensors";
const String DEVICE_PATH = "/smart_dam/device";
const String COMMAND_PATH = "/smart_dam/commands";

const String PREDICTION_PATH = "/smart_dam/prediction";
const String HISTORY_PATH = "/smart_dam/history";

// ==========================================================
// 10. FLOW SENSOR INTERRUPT
// ==========================================================

void IRAM_ATTR countPulse() {
  pulseCount++;
}

// ==========================================================
// 11. TIMESTAMP
// ==========================================================

String getCurrentTime() {

  time_t now = time(nullptr);

  if (now < 1700000000) {
    return "time_not_synced";
  }

  struct tm* timeInfo = localtime(&now);

  char buffer[25];

  strftime(
    buffer,
    sizeof(buffer),
    "%Y-%m-%d %H:%M:%S",
    timeInfo
  );

  return String(buffer);
}

// ==========================================================
// 12. READ ULTRASONIC SENSOR
// ==========================================================

void readUltrasonic() {

  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);

  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);

  digitalWrite(TRIG_PIN, LOW);

  unsigned long duration = pulseIn(
    ECHO_PIN,
    HIGH,
    30000
  );

  if (duration == 0) {

    distanceCm = -1.0;
    upstreamLevelCm = -1.0;

    return;
  }

  distanceCm = duration * 0.0343 / 2.0;

  if (
    ULTRASONIC_MOUNTED &&
    distanceCm >= 2.0 &&
    distanceCm <= DAM_HEIGHT_CM + 2.0
  ) {

    upstreamLevelCm =
      DAM_HEIGHT_CM - distanceCm;

    if (upstreamLevelCm < 0.0) {
      upstreamLevelCm = 0.0;
    }

  } else {

    upstreamLevelCm = -1.0;
  }
}

// ==========================================================
// 13. READ FLOW SENSOR
// ==========================================================

void readFlowSensor() {

  noInterrupts();

  unsigned long pulses = pulseCount;
  pulseCount = 0;

  interrupts();

  flowRate = pulses / CALIBRATION_FACTOR;
}

// ==========================================================
// 14. TINYML RANDOM FOREST PREDICTION
// ==========================================================

void runTinyMLPrediction() {

  // Check whether the water-level reading is valid

  if (upstreamLevelCm < 0.0) {

    predictionReady = false;

    Serial.println("TinyML: Invalid water-level reading.");

    return;
  }

  // Collect the first valid readings

  if (!previousReadingsAvailable) {

    previousLevelCm = upstreamLevelCm;
    previousInflowLpm = flowRate;

    previousReadingsAvailable = true;

    predictionReady = false;

    Serial.println("TinyML: Collecting initial readings.");

    return;
  }

  // Four inputs in the same order as Python training:
  //
  // 1. current_level_cm
  // 2. previous_level_cm
  // 3. current_inflow_lpm
  // 4. previous_inflow_lpm

  float modelInput[4] = {

    upstreamLevelCm,
    previousLevelCm,
    flowRate,
    previousInflowLpm

  };

  // Run Random Forest model

  predictedLevelCm = predictRandomForest(modelInput);

  predictionReady = true;

  // Print prediction

  Serial.println();
  Serial.println("========== TINYML PREDICTION ==========");

  Serial.print("Current Level: ");
  Serial.print(upstreamLevelCm, 2);
  Serial.println(" cm");

  Serial.print("Previous Level: ");
  Serial.print(previousLevelCm, 2);
  Serial.println(" cm");

  Serial.print("Current Inflow: ");
  Serial.print(flowRate, 2);
  Serial.println(" L/min");

  Serial.print("Previous Inflow: ");
  Serial.print(previousInflowLpm, 2);
  Serial.println(" L/min");

  Serial.print("Predicted Level (30 seconds ahead): ");
  Serial.print(predictedLevelCm, 2);
  Serial.println(" cm");

  Serial.println("=======================================");

  // Update previous readings

  previousLevelCm = upstreamLevelCm;
  previousInflowLpm = flowRate;
}

// ==========================================================
// 15. READ ALL SENSORS
// ==========================================================

void readSensors() {

  readUltrasonic();

  readFlowSensor();

  runTinyMLPrediction();
}

// ==========================================================
// 16. PRINT SENSOR READINGS
// ==========================================================

void printSensorReadings() {

  Serial.println();
  Serial.println("========== SENSOR READINGS ==========");

  Serial.print("Ultrasonic Distance: ");

  if (distanceCm >= 0.0) {

    Serial.print(distanceCm, 2);
    Serial.println(" cm");

  } else {

    Serial.println("Unavailable / no echo");
  }

  Serial.print("Upstream Water Level: ");

  if (upstreamLevelCm >= 0.0) {

    Serial.print(upstreamLevelCm, 2);
    Serial.println(" cm");

  } else {

    Serial.println("Unavailable - check mounting/reference");
  }

  Serial.print("Flow Rate: ");
  Serial.print(flowRate, 2);
  Serial.println(" L/min");

  Serial.print("TinyML Prediction: ");

  if (predictionReady) {

    Serial.print(predictedLevelCm, 2);
    Serial.println(" cm");

  } else {

    Serial.println("Waiting for valid readings");
  }

  Serial.println("=====================================");
}

// ==========================================================
// 17. SERVO CONTROL
// ==========================================================

void applyGateCommand(bool state) {

  gateOpen = state;

  if (gateOpen) {

    gateServo.write(180);

    Serial.println("SERVO: GATE OPEN - 180 DEGREES");

  } else {

    gateServo.write(0);

    Serial.println("SERVO: GATE CLOSED - 0 DEGREES");
  }
}

// ==========================================================
// 18. BUZZER CONTROL
// ==========================================================

void applyBuzzerCommand(bool state) {

  buzzerOn = state;

  if (buzzerOn) {

    tone(BUZZER_PIN, 2000);

    Serial.println("BUZZER: ON - 2000 Hz");

  } else {

    noTone(BUZZER_PIN);
    digitalWrite(BUZZER_PIN, LOW);

    Serial.println("BUZZER: OFF");
  }
}

// ==========================================================
// 19. GREEN LED CONTROL
// ==========================================================

void applyGreenLedCommand(bool state) {

  greenLedOn = state;

  digitalWrite(
    GREEN_LED,
    greenLedOn ? HIGH : LOW
  );

  Serial.println(
    greenLedOn ? "GREEN LED: ON" : "GREEN LED: OFF"
  );
}

// ==========================================================
// 20. RED LED CONTROL
// ==========================================================

void applyRedLedCommand(bool state) {

  redLedOn = state;

  digitalWrite(
    RED_LED,
    redLedOn ? HIGH : LOW
  );

  Serial.println(
    redLedOn ? "RED LED: ON" : "RED LED: OFF"
  );
}

// ==========================================================
// 21. RECEIVE FIREBASE COMMANDS
// ==========================================================

void receiveFirebaseCommands() {

  bool commandValue = false;

  // ---------------- GATE ----------------

  if (
    Firebase.getBool(
      fbdo,
      COMMAND_PATH + "/gate_open",
      &commandValue
    )
  ) {

    if (commandValue != gateOpen) {
      applyGateCommand(commandValue);
    }

  } else {

    Serial.print("Gate command read error: ");
    Serial.println(fbdo.errorReason());
  }

  // ---------------- BUZZER ----------------

  if (
    Firebase.getBool(
      fbdo,
      COMMAND_PATH + "/buzzer_on",
      &commandValue
    )
  ) {

    if (commandValue != buzzerOn) {
      applyBuzzerCommand(commandValue);
    }

  } else {

    Serial.print("Buzzer command read error: ");
    Serial.println(fbdo.errorReason());
  }

  // ---------------- GREEN LED ----------------

  if (
    Firebase.getBool(
      fbdo,
      COMMAND_PATH + "/green_led_on",
      &commandValue
    )
  ) {

    if (commandValue != greenLedOn) {
      applyGreenLedCommand(commandValue);
    }

  } else {

    Serial.print("Green LED command read error: ");
    Serial.println(fbdo.errorReason());
  }

  // ---------------- RED LED ----------------

  if (
    Firebase.getBool(
      fbdo,
      COMMAND_PATH + "/red_led_on",
      &commandValue
    )
  ) {

    if (commandValue != redLedOn) {
      applyRedLedCommand(commandValue);
    }

  } else {

    Serial.print("Red LED command read error: ");
    Serial.println(fbdo.errorReason());
  }
}

// ==========================================================
// 22. UPLOAD SENSOR DATA
// ==========================================================

void uploadSensorData() {

  FirebaseJson json;

  json.set("distance_cm", distanceCm);

  json.set(
    "upstream_level_cm",
    upstreamLevelCm
  );

  json.set(
    "current_inflow_lpm",
    flowRate
  );

  json.set(
    "last_updated",
    getCurrentTime()
  );

  if (
    Firebase.set(
      fbdo,
      SENSOR_PATH,
      json
    )
  ) {

    Serial.println("Firebase: Sensor data uploaded!");

  } else {

    Serial.print("Sensor upload error: ");
    Serial.println(fbdo.errorReason());
  }
}

// ==========================================================
// 23. UPLOAD TINYML PREDICTION
// ==========================================================

void uploadPrediction() {

  if (!predictionReady) {
    return;
  }

  FirebaseJson json;

  json.set(
    "predicted_level_cm",
    predictedLevelCm
  );

  json.set(
    "prediction_time",
    getCurrentTime()
  );

  json.set(
    "prediction_horizon_seconds",
    30
  );

  if (
    Firebase.set(
      fbdo,
      PREDICTION_PATH,
      json
    )
  ) {

    Serial.println("Firebase: TinyML prediction uploaded!");

  } else {

    Serial.print("Prediction upload error: ");
    Serial.println(fbdo.errorReason());
  }
}

// ==========================================================
// 24. UPLOAD PREDICTION HISTORY
// ==========================================================

void uploadPredictionHistory() {

  if (!predictionReady || upstreamLevelCm < 0.0) {
    return;
  }

  FirebaseJson json;

  json.set(
    "timestamp",
    getCurrentTime()
  );

  json.set(
    "actual_level_cm",
    upstreamLevelCm
  );

  json.set(
    "inflow_lpm",
    flowRate
  );

  json.set(
    "predicted_level_cm",
    predictedLevelCm
  );

  json.set(
    "prediction_horizon_seconds",
    30
  );

  if (
    Firebase.pushJSON(
      fbdo,
      HISTORY_PATH,
      json
    )
  ) {

    Serial.println("Firebase: Prediction history saved!");

  } else {

    Serial.print("History upload error: ");
    Serial.println(fbdo.errorReason());
  }
}

// ==========================================================
// 25. UPLOAD DEVICE STATUS
// ==========================================================

void uploadDeviceStatus() {

  FirebaseJson json;

  json.set("status", "online");

  json.set(
    "last_seen",
    getCurrentTime()
  );

  json.set(
    "gate_state",
    gateOpen ? "open" : "closed"
  );

  json.set("buzzer_state", buzzerOn);

  json.set("green_led_state", greenLedOn);

  json.set("red_led_state", redLedOn);

  if (
    Firebase.set(
      fbdo,
      DEVICE_PATH,
      json
    )
  ) {

    Serial.println("Firebase: Device status updated!");

  } else {

    Serial.print("Device status error: ");
    Serial.println(fbdo.errorReason());
  }
}

// ==========================================================
// 26. CONNECT TO WIFI
// ==========================================================

void connectWiFi() {

  Serial.println();
  Serial.println("Connecting to Wi-Fi...");

  WiFi.mode(WIFI_STA);

  WiFi.setSleepMode(WIFI_NONE_SLEEP);
  WiFi.setAutoReconnect(true);

  WiFi.begin(
    WIFI_SSID,
    WIFI_PASSWORD
  );

  unsigned long startTime = millis();

  while (
    WiFi.status() != WL_CONNECTED &&
    millis() - startTime < 20000
  ) {

    Serial.print(".");

    delay(300);

    yield();
  }

  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {

    Serial.println("Wi-Fi connected!");

    Serial.print("IP Address: ");
    Serial.println(WiFi.localIP());

    Serial.print("Signal strength: ");
    Serial.print(WiFi.RSSI());
    Serial.println(" dBm");

  } else {

    Serial.println("Wi-Fi connection timed out.");
  }
}

// ==========================================================
// 27. NETWORK DIAGNOSTICS
// ==========================================================

void printNetworkDiagnostics() {

  Serial.println();
  Serial.println("========== NETWORK DIAGNOSTICS ==========");

  Serial.print("Wi-Fi status: ");
  Serial.println(WiFi.status());

  Serial.print("IP address: ");
  Serial.println(WiFi.localIP());

  Serial.print("Signal strength: ");
  Serial.print(WiFi.RSSI());
  Serial.println(" dBm");

  Serial.print("Free heap: ");
  Serial.print(ESP.getFreeHeap());
  Serial.println(" bytes");

  Serial.println("=========================================");
}

// ==========================================================
// 28. SETUP
// ==========================================================

void setup() {

  Serial.begin(115200);

  delay(500);

  Serial.println();
  Serial.println("=========================================");
  Serial.println("       DAMGUARD SMART DAM SYSTEM");
  Serial.println("=========================================");

  // Sensor pins

  pinMode(FLOW_PIN, INPUT_PULLUP);

  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);

  // Actuator pins

  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(GREEN_LED, OUTPUT);
  pinMode(RED_LED, OUTPUT);

  // Initial output states

  digitalWrite(TRIG_PIN, LOW);
  digitalWrite(BUZZER_PIN, LOW);
  digitalWrite(GREEN_LED, LOW);
  digitalWrite(RED_LED, LOW);

  // Servo initialization

  gateServo.attach(SERVO_PIN);
  gateServo.write(0);

  // Flow sensor interrupt

  attachInterrupt(
    digitalPinToInterrupt(FLOW_PIN),
    countPulse,
    FALLING
  );

  // Connect Wi-Fi

  connectWiFi();

  printNetworkDiagnostics();

  // Nepal timezone: UTC +05:45

  configTime(
    20700,
    0,
    "pool.ntp.org",
    "time.nist.gov"
  );

  // Firebase configuration

  config.api_key = API_KEY;

  config.database_url = DATABASE_URL;

  auth.user.email = USER_EMAIL;

  auth.user.password = USER_PASSWORD;

  config.token_status_callback = tokenStatusCallback;

  // Wi-Fi reconnection support

  Firebase.reconnectNetwork(true);

  // SSL buffer configuration

  fbdo.setBSSLBufferSize(4096, 1024);

  fbdo.setResponseSize(2048);

  // Firebase server response timeout

  config.timeout.serverResponse = 15000;

  // Start Firebase authentication

  Firebase.begin(
    &config,
    &auth
  );

  Serial.println();
  Serial.println("Firebase initialization started.");

  Serial.println("Authentication will be handled in loop().");

  Serial.println();
  Serial.println("========== DAMGUARD READY ==========");

  Serial.println("Sensor readings: every 1 second");
  Serial.println("Firebase sensor uploads: every 2 seconds");
  Serial.println("Firebase prediction uploads: every 2 seconds");
  Serial.println("Firebase history uploads: every 10 seconds");
  Serial.println("Firebase device status: every 2 seconds");
  Serial.println("Firebase command checks: every 1.5 seconds");
}

// ==========================================================
// 29. MAIN LOOP
// ==========================================================

void loop() {

  unsigned long currentMillis = millis();

  // ---------------- WIFI CONNECTION ----------------

  if (WiFi.status() != WL_CONNECTED) {

    if (
      currentMillis - previousWiFiMillis >=
      WIFI_RETRY_INTERVAL
    ) {

      previousWiFiMillis = currentMillis;

      Serial.println("Wi-Fi disconnected. Reconnecting...");

      WiFi.reconnect();
    }
  }

  // ---------------- SENSOR READING ----------------

  if (
    currentMillis - previousSensorMillis >=
    SENSOR_INTERVAL
  ) {

    previousSensorMillis = currentMillis;

    readSensors();
  }

  // ---------------- SERIAL MONITOR OUTPUT ----------------

  if (
    currentMillis - previousSerialMillis >=
    SERIAL_INTERVAL
  ) {

    previousSerialMillis = currentMillis;

    printSensorReadings();
  }

  // Firebase.ready() handles authentication
  // and token refresh.

  bool firebaseReady = Firebase.ready();

  // ---------------- FIREBASE OPERATIONS ----------------

  if (
    WiFi.status() == WL_CONNECTED &&
    firebaseReady
  ) {

    // Upload sensor data every 2 seconds

    if (
      currentMillis - previousUploadMillis >=
      UPLOAD_INTERVAL
    ) {

      previousUploadMillis = currentMillis;

      uploadSensorData();
    }

    // Upload device status every 2 seconds

    if (
      currentMillis - previousDeviceStatusMillis >=
      DEVICE_STATUS_INTERVAL
    ) {

      previousDeviceStatusMillis = currentMillis;

      uploadDeviceStatus();
    }

    // Receive actuator commands every 1.5 seconds

    if (
      currentMillis - previousCommandMillis >=
      COMMAND_INTERVAL
    ) {

      previousCommandMillis = currentMillis;

      receiveFirebaseCommands();
    }

    // Upload TinyML prediction every 2 seconds

    if (
      currentMillis - previousPredictionUploadMillis >=
      PREDICTION_UPLOAD_INTERVAL
    ) {

      previousPredictionUploadMillis = currentMillis;

      uploadPrediction();
    }

    // Save prediction history every 10 seconds

    if (
      currentMillis - previousHistoryUploadMillis >=
      HISTORY_UPLOAD_INTERVAL
    ) {

      previousHistoryUploadMillis = currentMillis;

      uploadPredictionHistory();
    }
  }

  yield();
}
