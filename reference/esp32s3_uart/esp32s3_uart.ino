// UART link test, ESP32-S3 side: answers every "ping N" from the S32K344 with "pong N".
//   GPIO17 (UART1 TX) -> S32K344 PTA2 (RX)
//   GPIO18 (UART1 RX) <- S32K344 PTA3 (TX)
//   GND               -- GND
// The conversation is also printed on the USB serial port at 115200.

static const int LINK_TX = 17;
static const int LINK_RX = 18;

static char line[32];
static size_t len = 0;

void setup() {
  Serial.begin(115200);
  Serial1.begin(115200, SERIAL_8N1, LINK_RX, LINK_TX);
  Serial.println("ESP32-S3 UART test: link on UART1 (GPIO18 RX, GPIO17 TX), 115200 8N1");
}

void loop() {
  while (Serial1.available()) {
    char c = (char)Serial1.read();
    if (c == '\r') continue;
    if (c != '\n') {
      if (len < sizeof(line) - 1) line[len++] = c;
      continue;
    }

    line[len] = 0;
    len = 0;
    if (strncmp(line, "ping ", 5) == 0) {
      Serial1.print("pong ");
      Serial1.print(line + 5);
      Serial1.print('\n');
      Serial.print("rx '");
      Serial.print(line);
      Serial.print("' -> replied pong ");
      Serial.println(line + 5);
    } else {
      Serial.print("unexpected: ");
      Serial.println(line);
    }
  }
}
