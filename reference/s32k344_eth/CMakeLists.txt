cmake_minimum_required(VERSION 3.16)
project(s32k344_eth C ASM)

set(CPU_FLAGS -mcpu=cortex-m7 -mthumb -mfloat-abi=soft)

add_executable(${PROJECT_NAME}.elf
  src/boot_header.c
  src/start.c
  src/main.c
  src/board.c
  src/eth.c
  src/net.c
  src/startup.S
)

target_compile_options(${PROJECT_NAME}.elf PRIVATE
  ${CPU_FLAGS} -Os -g3 -Wall -Wextra -ffreestanding -fno-tree-loop-distribute-patterns -ffunction-sections -fdata-sections)
target_link_options(${PROJECT_NAME}.elf PRIVATE
  ${CPU_FLAGS} -nostartfiles -nostdlib
  -T${CMAKE_SOURCE_DIR}/ld/s32k344.ld
  -Wl,--gc-sections -Wl,-Map=${PROJECT_NAME}.map)
target_link_libraries(${PROJECT_NAME}.elf PRIVATE gcc)
set_target_properties(${PROJECT_NAME}.elf PROPERTIES LINK_DEPENDS ${CMAKE_SOURCE_DIR}/ld/s32k344.ld)

add_custom_command(TARGET ${PROJECT_NAME}.elf POST_BUILD
  COMMAND ${CMAKE_SIZE} $<TARGET_FILE:${PROJECT_NAME}.elf>
  COMMAND ${CMAKE_OBJCOPY} -O ihex $<TARGET_FILE:${PROJECT_NAME}.elf> ${PROJECT_NAME}.hex
  COMMAND ${CMAKE_OBJCOPY} -O binary $<TARGET_FILE:${PROJECT_NAME}.elf> ${PROJECT_NAME}.bin)
