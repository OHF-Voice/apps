# Changelog

# 2.2.3

- Stop sending an `esphome` Supervisor discovery message. Home Assistant reserves it for the ESPHome Device Builder dashboard, so it failed with `KeyError: 'host'` at startup. The satellite is still discovered via mDNS [#55](https://github.com/OHF-Voice/apps/issues/55)

# 2.2.2

- Fix startup failure when `enable_continue_conversation_sound` is enabled [#49](https://github.com/OHF-Voice/apps/issues/49)

# 2.2.1

- Update to linux-voice-assistant [2.2.1](https://github.com/OHF-Voice/linux-voice-assistant/releases/tag/v2.2.1)
- Add the option to enable continue conversation sound

# 2.2.0

- Update to linux-voice-assistant [2.2.0](https://github.com/OHF-Voice/linux-voice-assistant/releases/tag/v2.2.0)
- Timers can now be stopped from the dashboard using a switch [#713](https://github.com/OHF-Voice/linux-voice-assistant/pull/713)
- 2nd-Wake-Word Verification: Send the audio before a wake word so Home Assistant can verify it [#549](https://github.com/OHF-Voice/linux-voice-assistant/pull/549) (can be enabled via the new voice pipeline configuration option)
- The `peripheral_startup_wait` has been replaced with status handshake: [#720](https://github.com/OHF-Voice/linux-voice-assistant/pull/720)

# 2.1.1

- Update to linux-voice-assistant [2.1.1](https://github.com/OHF-Voice/linux-voice-assistant/releases/tag/v2.1.1)

# 2.1.0

- Update to linux-voice-assistant [2.1.0](https://github.com/OHF-Voice/linux-voice-assistant/releases/tag/v2.1.0)

# 2.0.0

- Update to linux-voice-assistant [2.0.0](https://github.com/OHF-Voice/linux-voice-assistant/releases/tag/v2.0.0)
- **Breaking:** wake words use the new directory layout with `internal`, `downloaded` and `custom` folders in `/share/assist_satellite/wakewords` [#591](https://github.com/OHF-Voice/linux-voice-assistant/pull/591). The `download_dir` option was removed. Put your own wake words in `/share/assist_satellite/wakewords/custom/microwakeword` (or `openwakeword`). Wake words that Home Assistant sent before are downloaded again and have to be selected again in Home Assistant.
- Initial sendspin support control a Sendspin player such as the Local Audio app and duck it while the assistant is active [#638](https://github.com/OHF-Voice/linux-voice-assistant/pull/638) New options `enable_sendspin_bridge`, `sendspin_control_dir` and `sendspin_player_duck_mode`. The app now has read-only access to the config folders of other apps to find the player's control socket.
- Timers can countdown and ring locally even when HA is disconnected [#417](https://github.com/OHF-Voice/linux-voice-assistant/pull/417)
- Add the `mpv_player_duck_mode` option to pause the music instead of lowering it while ducking [#603](https://github.com/OHF-Voice/linux-voice-assistant/pull/603)
- Add the `wake_word_2` option to select the second default wake word [#575](https://github.com/OHF-Voice/linux-voice-assistant/pull/575)
- Add the `enable_zeroconf` option to disable the mDNS announcement [#585](https://github.com/OHF-Voice/linux-voice-assistant/pull/585)
- Add the `music_output_device` option to use a separate output for music

# 1.1.18

- Update to linux-voice-assistant [1.1.18](https://github.com/OHF-Voice/linux-voice-assistant/releases/tag/v1.1.18)

# 1.1.17

- Update to linux-voice-assistant [1.1.17](https://github.com/OHF-Voice/linux-voice-assistant/releases/tag/v1.1.17)
- Add pipeline ended sound [#267](https://github.com/OHF-Voice/linux-voice-assistant/pull/267)

# 1.1.16

- Update to linux-voice-assistant [1.1.16](https://github.com/OHF-Voice/linux-voice-assistant/releases/tag/v1.1.16)
- Add the continue_conversation_delay option [#29](https://github.com/OHF-Voice/apps/pull/29)

# 1.1.15

- Update to linux-voice-assistant [1.1.15](https://github.com/OHF-Voice/linux-voice-assistant/releases/tag/v1.1.15)

# 1.1.14

- Update to linux-voice-assistant [1.1.14](https://github.com/OHF-Voice/linux-voice-assistant/releases/tag/v1.1.14)
- Add audio input and output device settings

# 1.1.13

- Update to linux-voice-assistant [1.1.13](https://github.com/OHF-Voice/linux-voice-assistant/releases/tag/v1.1.13)
- Enable leds&buttons control via peripheral websocket api [#266](https://github.com/OHF-Voice/linux-voice-assistant/pull/266)

## 1.1.12

- Update to linux-voice-assistant [1.1.12](https://github.com/OHF-Voice/linux-voice-assistant/releases/tag/v1.1.12)
- Correct the sound file paths [#7](https://github.com/OHF-Voice/apps/pull/7)

## 1.1.11

- Update to linux-voice-assistant [1.1.11](https://github.com/OHF-Voice/linux-voice-assistant/releases/tag/v1.1.11)
- Fix executable permissions [#4](https://github.com/OHF-Voice/apps/pull/4)

## 1.0.0

### Linux Voice Assistant App ([linux voice assistant](https://github.com/OHF-Voice/linux-voice-assistant))

- Initial release of the Linux Voice Assistant App
- Uses the ESPHome satellite protocol for seamless integration with Home Assistant
- Automatic discovery via ESPHome integration using built-in mDNS/zeroconf
- Local wake word detection using microWakeWord and openWakeWord models
- Dual assistant support with selectable wake words
- Configurable wake word model, audio devices, refractory period, and thinking sound
- Start and continue conversation features
- Stop word support for announcements and timers
- Automatic timer stop after the set duration (default: 15 mins)
- Persistent preferences (active wake word, volume) across restarts in `/share/assist_satellite/preferences.json`
- Support for custom wake word models downloaded from Home Assistant, stored in `/share/assist_satellite/local`
- Satellite name, mute switch, and thinking sound toggle exposed as entities in Home Assistant
- New media player entity with volume control for both satellite and media player

