// CAN test, ESP32-S3 side: replies to every frame with ID 0x100 from the S32K344 with ID 0x200 and the same payload.
//   GPIO4 -> SN65HVD230 TX (D), GPIO5 <- SN65HVD230 RX (R), 500 kbit/s classic CAN.
// Status is printed on the USB serial port (COM) at 115200.

#include "driver/twai.h"

static const gpio_num_t CAN_TX_PIN = GPIO_NUM_4;
static const gpio_num_t CAN_RX_PIN = GPIO_NUM_5;
static const uint32_t ID_REQUEST = 0x100;
static const uint32_t ID_REPLY = 0x200;

static uint32_t replies = 0;
static uint32_t last_status = 0;

void setup() {
  Serial.begin(115200);
  delay(500);

  twai_general_config_t general = TWAI_GENERAL_CONFIG_DEFAULT(CAN_TX_PIN, CAN_RX_PIN, TWAI_MODE_NORMAL);
  general.rx_queue_len = 20;
  twai_timing_config_t timing = TWAI_TIMING_CONFIG_500KBITS();
  twai_filter_config_t filter = TWAI_FILTER_CONFIG_ACCEPT_ALL();

  if (twai_driver_install(&general, &timing, &filter) != ESP_OK || twai_start() != ESP_OK) {
    Serial.println("TWAI start failed");
    while (true) delay(1000);
  }
  Serial.println("ESP32-S3 CAN test: TX GPIO4, RX GPIO5, 500 kbit/s, replying to ID 0x100 with ID 0x200");
}

void loop() {
  twai_message_t msg;
  if (twai_receive(&msg, pdMS_TO_TICKS(100)) == ESP_OK && !msg.rtr && msg.identifier == ID_REQUEST) {
    twai_message_t reply = {};
    reply.identifier = ID_REPLY;
    reply.data_length_code = msg.data_length_code;
    memcpy(reply.data, msg.data, msg.data_length_code);

    if (twai_transmit(&reply, pdMS_TO_TICKS(50)) == ESP_OK) {
      replies++;
      Serial.printf("rx 0x%03X seq=%u -> replied 0x%03X (%u total)\n", (unsigned)msg.identifier,
                    (unsigned)(msg.data[0] | (msg.data[1] << 8) | (msg.data[2] << 16) | ((uint32_t)msg.data[3] << 24)),
                    (unsigned)ID_REPLY, (unsigned)replies);
    } else {
      Serial.println("reply could not be queued");
    }
  }

  if (millis() - last_status > 5000) {
    last_status = millis();
    twai_status_info_t st;
    if (twai_get_status_info(&st) == ESP_OK) {
      Serial.printf("status: state=%d tx_err=%u rx_err=%u bus_err=%u rx_missed=%u\n", (int)st.state,
                    (unsigned)st.tx_error_counter, (unsigned)st.rx_error_counter, (unsigned)st.bus_error_count,
                    (unsigned)st.rx_missed_count);
    }
  }
}
