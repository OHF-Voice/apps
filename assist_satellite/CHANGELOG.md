## Changelog

# 2.1.0

- Update to linux-voice-assistant [2.1.0](https://github.com/OHF-Voice/linux-voice-assistant/releases/tag/v2.1.0)

# 2.0.0

- Update to linux-voice-assistant [2.0.0](https://github.com/OHF-Voice/linux-voice-assistant/releases/tag/v2.0.0)
- Wake word directory layout with internal, downloaded and custom [#591](https://github.com/OHF-Voice/linux-voice-assistant/pull/591)
- Initial sendspin support [#638](https://github.com/OHF-Voice/linux-voice-assistant/pull/638)
- Timers can countdown and ring locally even when HA is disconnected [#417](https://github.com/OHF-Voice/linux-voice-assistant/pull/417)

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

