"""Canonical MASSIVE intent catalog and human-readable definitions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class IntentDefinition:
    name: str
    domain: str
    description: str


_ROWS = [
    ("alarm_query", "alarm", "Ask about an existing alarm or when an alarm is set."),
    ("alarm_remove", "alarm", "Cancel, delete, or turn off an existing alarm."),
    ("alarm_set", "alarm", "Create or set a new alarm for a specified time."),
    ("audio_volume_down", "audio", "Decrease the device or media volume."),
    ("audio_volume_mute", "audio", "Mute or silence the device audio."),
    ("audio_volume_other", "audio", "Ask about or change volume in a way not covered by up, down, or mute."),
    ("audio_volume_up", "audio", "Increase the device or media volume."),
    ("calendar_query", "calendar", "Ask about calendar events, appointments, or schedule."),
    ("calendar_remove", "calendar", "Delete or cancel a calendar event."),
    ("calendar_set", "calendar", "Create or add a calendar event or appointment."),
    ("cooking_query", "cooking", "Ask a general cooking question that is not a recipe request."),
    ("cooking_recipe", "cooking", "Request a recipe or instructions for preparing food."),
    ("datetime_convert", "datetime", "Convert a date or time between locations, zones, or formats."),
    ("datetime_query", "datetime", "Ask for the current date, day, or time."),
    ("email_addcontact", "email", "Add a person or address to email contacts."),
    ("email_query", "email", "Ask about received, sent, unread, or other email messages."),
    ("email_querycontact", "email", "Ask for an email contact or a person's email address."),
    ("email_sendemail", "email", "Compose or send an email message."),
    ("general_greet", "general", "Greet the assistant or start a polite interaction."),
    ("general_joke", "general", "Ask the assistant to tell a joke."),
    ("general_quirky", "general", "Ask a quirky, personal, or miscellaneous question about the assistant."),
    ("iot_cleaning", "iot", "Control or schedule a robotic cleaning device."),
    ("iot_coffee", "iot", "Control a connected coffee maker or request coffee preparation."),
    ("iot_hue_lightchange", "iot", "Change a smart light's color."),
    ("iot_hue_lightdim", "iot", "Dim a smart light or reduce its brightness."),
    ("iot_hue_lightoff", "iot", "Turn a smart light off."),
    ("iot_hue_lighton", "iot", "Turn a smart light on."),
    ("iot_hue_lightup", "iot", "Brighten a smart light or increase its brightness."),
    ("iot_wemo_off", "iot", "Turn off a Wemo smart plug or connected device."),
    ("iot_wemo_on", "iot", "Turn on a Wemo smart plug or connected device."),
    ("lists_createoradd", "lists", "Create a list or add an item to a list."),
    ("lists_query", "lists", "Read, search, or ask what is on a list."),
    ("lists_remove", "lists", "Remove an item from a list or delete a list."),
    ("music_dislikeness", "music", "Express dislike for a song, artist, or current music."),
    ("music_likeness", "music", "Express liking for a song, artist, or current music."),
    ("music_query", "music", "Ask for information about music, a song, or an artist."),
    ("music_settings", "music", "Change playback mode or another music setting."),
    ("news_query", "news", "Request news, headlines, or an update on current events."),
    ("play_audiobook", "play", "Play or resume an audiobook."),
    ("play_game", "play", "Start or play a game."),
    ("play_music", "play", "Play a song, artist, album, playlist, or music generally."),
    ("play_podcasts", "play", "Play or resume a podcast."),
    ("play_radio", "play", "Play a radio station or radio content."),
    ("qa_currency", "qa", "Ask about currency values or currency conversion."),
    ("qa_definition", "qa", "Ask for the meaning or definition of a word or concept."),
    ("qa_factoid", "qa", "Ask a factual general-knowledge question."),
    ("qa_maths", "qa", "Ask the assistant to calculate or solve a mathematics problem."),
    ("qa_stock", "qa", "Ask about a stock price, market value, or stock performance."),
    ("recommendation_events", "recommendation", "Ask for an event recommendation."),
    ("recommendation_locations", "recommendation", "Ask for a place or location recommendation."),
    ("recommendation_movies", "recommendation", "Ask for a movie recommendation."),
    ("social_post", "social", "Create or publish a social-media post."),
    ("social_query", "social", "Ask about social-media activity, posts, or updates."),
    ("takeaway_order", "takeaway", "Place or modify a takeaway or food-delivery order."),
    ("takeaway_query", "takeaway", "Ask about takeaway options or the status of a food order."),
    ("transport_query", "transport", "Ask about public transport, routes, or travel information."),
    ("transport_taxi", "transport", "Request, book, or ask about a taxi or ride."),
    ("transport_ticket", "transport", "Buy, book, or ask about a transport ticket."),
    ("transport_traffic", "transport", "Ask about road traffic or congestion."),
    ("weather_query", "weather", "Ask about current or forecast weather conditions."),
]

INTENTS = tuple(IntentDefinition(*row) for row in _ROWS)
INTENT_NAMES = tuple(item.name for item in INTENTS)
INTENT_BY_NAME = {item.name: item for item in INTENTS}
DOMAINS = tuple(dict.fromkeys(item.domain for item in INTENTS))


def validate_catalog(labels: set[str]) -> None:
    """Raise a useful error if the local dataset and catalog disagree."""
    expected = set(INTENT_NAMES)
    missing = sorted(labels - expected)
    extra = sorted(expected - labels)
    if missing or extra:
        raise ValueError(
            "Intent catalog mismatch. "
            f"Missing from catalog: {missing}; absent from dataset: {extra}"
        )
