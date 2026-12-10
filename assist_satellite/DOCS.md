# Assist Satellite

Use [Assist](https://www.home-assistant.io/voice_control/) voice assistant with
a local USB microphone for STT commands and a speaker for audio playback. This app uses the [ESPHome](https://esphome.io/) satellite protocol based on [Linux Voice Assistant](https://github.com/OHF-Voice/linux-voice-assistant) and is automatically discovered by Home Assistant via the ESPHome integration.

> [!NOTE]
> **Running Home Assistant OS in a virtual machine?**
> The microphone and speaker must be passed through from the host to the VM
> before this app can use them. How to do this depends on your hypervisor —
> consult its documentation for USB or audio device passthrough.

## How to use

After this app is installed and running it will be automatically discovered by
the ESPHome integration in Home Assistant. If auto discovery doesn't work, click the
following button:

[![Open your Home Assistant instance and start setting up a new integration.](https://my.home-assistant.io/badges/config_flow_start.svg)](https://my.home-assistant.io/redirect/config_flow_start/?domain=esphome)

Then, enter the device IP address (`127.0.0.1`, and `localhost` not working with the app yet. See [#24](https://github.com/OHF-Voice/linux-voice-assistant/issues/24#issuecomment-4320725122) ) with port 6053.

Once connected, the satellite exposes the following controls on its Home
Assistant device page:

- **Media Player** — volume control and media playback
- **Dual Assistant Pipeline** — Use two assistants simultaneously with different wake words, languages and settings (e.g. one uses cloud and one runs locally)
- **Mute switch** — disable/enable wake word detection at runtime
- **Thinking Sound switch** — toggle the processing sound that plays while the assistant thinks
- **Wake Word** — select the wake word model to use per assistant
- **Microphone volume** — control the microphone volume by fixed value
- **Mic Noise Suppression** — control the level of noise suppression applied to the microphone input
- **Mic Auto Gain** — control the level of automatic gain applied to the microphone input
- **Wake Word Sensitivity** — set the sensitivity of each assistant's wake word detection to reduce false positives or missed detections (lower cutoff means more sensitive, higher means less sensitive)
- **Stop Word Sensitivity** — set the sensitivity of the stop word detection to reduce false positives or missed detections (lower cutoff means more sensitive, higher means less sensitive)

## Wake words

Since Linux Voice Assistant 2.0.0 wake words are read from three folders, each
with a `microwakeword` and an `openwakeword` subfolder. In this app they are
located in `/share/assist_satellite/wakewords`:

| Folder       | Content                                              |
| ------------ | ---------------------------------------------------- |
| `internal`   | Wake words bundled with the app. Replaced on every start, do not put files here. |
| `downloaded` | Wake words that Home Assistant sent to the satellite. |
| `custom`     | Your own wake words.                                 |

To use your own wake word, copy the model (`.tflite`) and its `.json` file to
`/share/assist_satellite/wakewords/custom/microwakeword` (or `openwakeword`),
for example with the Samba share or SSH app, and set `wake_word` to its file
name without extension. If the same model exists in more than one folder,
`custom` wins over `downloaded`, which wins over `internal`.

> [!NOTE]
> **Updating from a version before 2.0.0?** The old `download_dir` option and
> the folder `/share/assist_satellite/local` are no longer used. Wake words that
> Home Assistant sent before are downloaded again. Home Assistant may still show
> "No wake word" or an old name in the wake word selects: choose the wake word
> again in each select. If a select keeps showing the old name, set it to
> "No wake word" once and then choose the wake word.

## Using Assist Satellite with the Local Audio app (Sendspin)

[Sendspin](https://sendspin-audio.com) is the playback and synchronization
protocol built into [Music Assistant](https://music-assistant.io). The
[Local Audio](https://github.com/music-assistant/local-audio-addon/blob/main/local_audio/README.md)
app turns the Home Assistant machine into a Music Assistant player, so music
can play on the same speaker that the satellite uses.

Assist Satellite can control such a player. While the assistant is talking, an
announcement is playing or a timer is ringing, the music is lowered to 50%
(ducked) and restored afterwards. Without this, the music would drown out the
assistant.

With the sendspin bridge active:

- The media player of the satellite reports `playing` while the Sendspin player
  plays and `idle` otherwise.
- Play, pause, stop, volume and mute from Home Assistant and from peripherals
  reach the Sendspin player.
- `media_player.play_media` with `sendspin://current` resumes the player. Other
  `sendspin://` URLs are ignored with a warning.

</details>

<details>
<summary><b>How it works</b></summary>

The Local Audio app places a control socket (`control.sock`) in its own config
folder. This app has read-only access to the config folders of other apps
(`/addon_configs`), finds the socket there, and uses it to read the playback
state and to send commands. In the default `pulse` mode, it additionally lowers
the volume of the player's stream in the Home Assistant audio system, which both
apps share.

> [!NOTE]
> Anything that can reach `control.sock` can control the player and read its
> pairing token. Only install apps you trust next to the Local Audio app.

</details>

<details>
<summary><b>Choosing the ducking mode</b></summary>

- **`pulse`** (default) lowers the audio stream of the Sendspin player on this
  machine to 50%. The Local Audio app has to play through the Home Assistant
  audio system, which it does as an app. The volume you had before is stored in
  the preferences file and restored afterwards, and a volume you change
  yourself while ducking is respected. Ducking sets all channels to the same
  level, so a stream balance is lost.
- **`duck`** lowers the volume of the player and its Sendspin group to 50%.
- **`stop`** stops the player and starts it again when the assistant is done.

The Local Audio app passes stream volume changes on to its Sendspin group, so in
`pulse` mode other players in the same group may be lowered as well. This has
been observed upstream but not confirmed in the player sources.

</details>

<details>
<summary><b>Troubleshooting</b></summary>

- **No ducking and `No Sendspin player found` in the log:** the Local Audio app
  was not running or not installed when the satellite started. Start it and
  restart Assist Satellite. If you run the player somewhere else, set
  `sendspin_control_dir` to the folder that contains `control.sock`.
- **More than one socket found:** the first one is used and a warning is
  logged. Set `sendspin_control_dir` to choose one.
- **The satellite finds the player but the music is not lowered:** make sure
  `sendspin_player_duck_mode` is `pulse` and the Local Audio app plays through
  the Home Assistant audio output. Enable `debug_logging` for details.
- **Turn it off:** set `enable_sendspin_bridge` to `false`.

</details>

## Configuration

<details>
<summary><b>General</b></summary>

### Option: `name`

Friendly name shown in Home Assistant. Leave empty to auto-generate from MAC address.

### Option: `port`

TCP port the ESPHome satellite server listens on (default: `6053`). Only change
this if you run multiple satellites on the same host.

</details>

<details>
<summary><b>Audio devices and microphone</b></summary>

### Option: `audio_input_device`

Soundcard name or index for microphone input. Leave empty to use the system
default. Enable `debug_logging` to list available devices in the log.

### Option: `audio_input_block_size`

Audio input block size in samples (default: `1024`).

### Option: `audio_output_device`

mpv audio device name for sound output. Leave empty to use the system default.
Enable `debug_logging` to list available devices in the log.

### Option: `music_output_device`

mpv audio device name used only for music and media playback. Leave empty to use
the same device as `audio_output_device`.

### Option: `mic_volume`

Control microphone volume by fixed value (default: `1.0` which is the maximum).

### Option: `mic_noise_suppression`

Microphone noise suppression level (0 is disabled, 4 is max). Disabled by default.

### Option: `mic_auto_gain`

Automatic volume boost for microphone (0 is disabled, 31 dbfs is max). Disabled by default.

</details>

<details>
<summary><b>Wake words and conversation</b></summary>

### Option: `wake_word`

File name of the wake word model (default: `okay_nabu`). Can also be changed at
runtime from Home Assistant voice assistant settings. See
[Wake words](#wake-words) for where models are read from.

### Option: `wake_word_2`

File name of the wake word model for the second assistant. Leave empty to use
the default of the satellite. Can also be changed at runtime from Home Assistant.

### Option: `voice_pipeline`

Voice pipeline to select at startup: `standard` or `beta`. Leave empty to keep
the saved selection (default: `standard` until changed). The selection can
also be changed at runtime from Home Assistant. `beta` enables wake word
verification by Home Assistant. It requires the [Voice support](https://www.home-assistant.io/integrations/voice_support) app and **Next-generation voice** enabled under **Settings > System > Labs** in
Home Assistant.

### Option: `stop_word`

ID of the stop word model (default: `stop`).

### Option: `refractory_seconds`

Minimum seconds between wake word activations to prevent double-triggers
(default: `2.0`).

### Option: `continue_conversation_delay`

Delay seconds before mic opens for continued conversation (default: `0.5`).

### Option: `listen_during_wake_sound`

Start listening while the wake sound is still playing. Disabled by default.

</details>

<details>
<summary><b>Sounds</b></summary>

### Option: `wakeup_sound`

Sound file played when wake word is detected (default: `/usr/src/sounds/wake_word_triggered.flac`).

### Option: `processing_sound`

Sound played while assistant is processing (default: `/usr/src/sounds/processing.wav`).

### Option: `timer_sound`

Sound file played when timer finishes (default: `/usr/src/sounds/timer_finished.flac`).

### Option: `mute_sound`

Sound file played when the microphone is muted (default: `/usr/src/sounds/mute_switch_on.flac`).

### Option: `unmute_sound`

Sound file played when the microphone is unmuted (default: `/usr/src/sounds/mute_switch_off.flac`).

### Option: `button_double_press_sound`

Sound played on button double press (default: `sounds/button_double_press.flac`).

### Option: `button_triple_press_sound`

Sound played on button triple press (default: `sounds/button_triple_press.flac`).

### Option: `button_long_press_sound`

Sound played on button long press (default: `sounds/button_long_press.flac`).

### Option: `pipeline_ended_sound`

Sound played when the voice pipeline ends without a response (e.g. no speech detected).

### Option: `enable_thinking_sound`

Play a short sound while the assistant processes a request (default: `false`).
Can be toggled at runtime from the Home Assistant device page.

### Option: `enable_continue_conversation_sound`
Play a short sound when the assistant opens the mic for continued conversation (default: `false`).

</details>

<details>
<summary><b>Media playback</b></summary>

### Option: `mpv_player_duck_mode`

What happens to the music played by the satellite itself while the assistant is
talking, an announcement is playing or a timer is ringing:

- `duck` lowers the music to 50% and restores it afterwards (default).
- `pause` pauses the music and resumes it afterwards. Music that was already
  paused stays paused.

This only affects the satellite's own media player. To duck a Sendspin player
such as the Local Audio app, see [Sendspin](#using-assist-satellite-with-the-local-audio-app-sendspin).

</details>

<details>
<summary><b>Sendspin bridge</b></summary>

### Option: `enable_sendspin_bridge`

Control a Sendspin player running beside the satellite and duck it while the
assistant is active (default: `true`). Without a Sendspin player this option has
no effect. See [Sendspin](#using-assist-satellite-with-the-local-audio-app-sendspin).

### Option: `sendspin_control_dir`

Directory that contains the `control.sock` of the Sendspin player. Leave empty
to detect the Local Audio app automatically (default: empty).

### Option: `sendspin_player_duck_mode`

How the Sendspin player is ducked (default: `pulse`):

- `pulse` lowers the PulseAudio stream of the player to 50%.
- `duck` lowers the volume of the player (and its Sendspin group) to 50%.
- `stop` stops the player and starts it again afterwards.

</details>

<details>
<summary><b>Network and peripherals</b></summary>

### Option: `enable_zeroconf`

Announce the satellite on the network via mDNS (default: `true`). When turned
off, the satellite opens no mDNS sockets and is not announced via mDNS. Home
Assistant still discovers the app through the Supervisor; if that fails, add the
device manually with the host IP address and port `6053`.

### Option: `peripheral_host`

Bind address for the peripheral WebSocket API (default: `0.0.0.0`).

### Option: `peripheral_port`

Port for the peripheral WebSocket API (default: `6055`).

### Option: `disable_peripheral_api`

Disable the peripheral WebSocket API entirely (default: `false`).

### Option: `peripheral_volume_step`

Volume change per button press, 0.0–1.0 (default: `0.05`).

### Option: `peripheral_startup_wait`

Seconds to wait for peripherals to register entities (default: `2.0`)

</details>

<details>
<summary><b>Timers and preferences</b></summary>

### Option: `timer_max_ring_seconds`

Seconds after which the timer stops ringing (default: `900` which is 15 minutes, `0` means infinite).

### Option: `preferences_file`

Path of the JSON file that stores runtime preferences such as the volume, the
selected wake words and the mute state (default: `/share/assist_satellite/preferences.json`).

</details>

<details>
<summary><b>Logging</b></summary>

### Option: `debug_logging`

Enable verbose debug logging.

### Option: `enable_colored_debug`

Print colored DEBUG messages to console. Disabled by default.

</details>

## Support

Got questions?

You have several options to get them answered:

- The [Home Assistant Discord Chat Server][discord].
- The Home Assistant [Community Forum][forum].
- Join the [Reddit subreddit][reddit] in [/r/homeassistant][reddit]

In case you've found a bug, please [open an issue on our GitHub][issue].

[discord]: https://www.home-assistant.io/join-chat
[forum]: https://community.home-assistant.io
[issue]: https://github.com/OHF-voice/apps/issues
[reddit]: https://reddit.com/r/homeassistant
