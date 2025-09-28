import logging
import requests
import os
import ast
import json
from aiohttp import web
import asyncio
import uuid
from utils import *
from nats.aio.client import Client as NATS
from nats.js import JetStreamContext
from botbuilder.core import (
    BotFrameworkAdapter,
    BotFrameworkAdapterSettings,
    TurnContext,
    MessageFactory,
    ConversationState,
    UserState,
    MemoryStorage,
    ActivityHandler
)
from botbuilder.schema import Activity
from botbuilder.dialogs import (
    DialogSet,
    WaterfallDialog,
    WaterfallStepContext,
    DialogTurnStatus,
    TextPrompt,
    PromptOptions,
    ConfirmPrompt
)
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, util

load_dotenv()

APP_ID = os.getenv("APP_ID")
APP_PASSWORD = os.getenv("APP_PASSWORD")

API_ENDPOINT = os.getenv("API_ENDPOINT")
API_KEY = os.getenv("API_KEY")
DATABASE = os.getenv("DATABASE")

NATS_SERVER_URL = os.getenv("NATS_SERVER_URL")
NATS_USERNAME = os.getenv("NATS_USERNAME")
NATS_PASSWORD = os.getenv("NATS_PASSWORD")
NATS_STREAM = os.getenv("NATS_STREAM", "cachestream")
NATS_TOPIC = os.getenv("NATS_TOPIC", "cached.responses")
DURABLE_NAME = f"subscriber_{uuid.uuid1()}" # create a unique subscriber for the NATS topic using uuid

db_creds = {
    "DB_USERNAME": os.getenv("DB_USERNAME"),
    "DB_PASS": os.getenv("DB_PASS"),
    "DB_HOSTNAME": os.getenv("DB_HOSTNAME"),
    "DB_DATABASE": os.getenv("DB_DATABASE")
}

llm_creds = {
    "AZURE_OPENAI_MODEL_NAME":os.getenv("AZURE_OPENAI_MODEL_NAME"),
    "AZURE_OPENAI_ENGINE":os.getenv("AZURE_OPENAI_ENGINE"),
    "AZURE_OPENAI_KEY":os.getenv("AZURE_OPENAI_KEY"),
    "AZURE_OPENAI_ENDPOINT":os.getenv("AZURE_OPENAI_ENDPOINT"),
    "AZURE_OPENAI_TYPE":os.getenv("AZURE_OPENAI_TYPE")
}


class TeamsBot(ActivityHandler):
    def __init__(self, conversation_state: ConversationState, user_state: UserState,
                 api_endpoint: str, functions_key: str, database: str):

        self.endpoint = api_endpoint
        self.functions_key = functions_key
        self.database = database
        self.conversation_state = conversation_state
        self.user_state = user_state
        self.dialog_state_accessor = self.conversation_state.create_property("DialogState")
        self.context_accessor = self.user_state.create_property("context")

        self.dialogs = DialogSet(self.dialog_state_accessor)
        self.dialogs.add(TextPrompt("text_prompt"))
        self.dialogs.add(ConfirmPrompt("confirm_prompt"))
        self.dialogs.add(WaterfallDialog("main_dialog", [
            self.ask_notebook_params_step,
            self.trigger_job_step,
            self.ask_another_question_step,
            self.check_another_question_step
        ]))

        # Sentence Transformer model
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        # Placeholder for cached questions (to be initialized asynchronously)
        self.cached_questions = []

    async def initialize_cached_questions(self, timeout=5):
        """
        Initializes cached questions by subscribing to NATS messages.
        This should be called in an async context after the bot is instantiated.
        """
        self.cached_questions = await self.subscribe_and_cache_messages(timeout=timeout)

    # async def initialize_cached_questions(self, timeout=5):
    #     if self.cached_questions:  # already initialized
    #         return
    #     self.cached_questions = await self.subscribe_and_cache_messages(timeout=timeout)

    async def subscribe_and_cache_messages(self, timeout=1):
        """
        Subscribes to a JetStream topic and stops after a timeout.

        Args:
            timeout (int): The number of seconds to run the subscriber.

        Returns:
            list: A list of cached messages.
        """
        cached_messages = []

        async def message_handler(msg):
            try:
                # Decode the message
                decoded_message = msg.data.decode()
                # print(decoded_message)
                # valid_json_message = decoded_message.replace("'", '"')

                # Parse the JSON and append to cached_messages
                cached_messages.append(ast.literal_eval(decoded_message))

                # Acknowledge the message
                await msg.ack()
            except Exception as e:
                print(f"Error processing message: {e}")

        # Connect to NATS
        nc = NATS()
        await nc.connect(
            servers=[NATS_SERVER_URL],
            user=NATS_USERNAME,
            password=NATS_PASSWORD
        )
        # Create a JetStream context
        js = JetStreamContext(nc)

        # Check if the stream exists; create it if not
        try:
            await js.stream_info(NATS_STREAM)
        except Exception:
            print(f"Stream '{NATS_STREAM}' does not exist. Creating...")
            await js.add_stream(name=NATS_STREAM, subjects=[NATS_TOPIC])

        # Subscribe with a durable subscription
        await js.subscribe(
            NATS_TOPIC,
            durable=DURABLE_NAME,
            cb=message_handler
        )

        # Wait for the timeout duration
        try:
            await asyncio.sleep(timeout)
        except asyncio.CancelledError:
            print("Subscriber has been stopped.")
        await nc.close()
        return cached_messages

    async def on_message_activity(self, turn_context: TurnContext):
        if turn_context.activity.value:
            action_data = turn_context.activity.value
            action = action_data.get("action")

            if action == "log_query":
                question = action_data.get("question")
                query_sql = action_data.get("query")

                if await self.publish_to_nats(NATS_TOPIC, {"question": question, "query": query_sql}):
                    await turn_context.send_activity("✅ The response has been saved to NATS.")
                else:
                    await turn_context.send_activity(
                        "⚠️ An error occurred while saving your response. Please try again.")
            return

        dialog_context = await self.dialogs.create_context(turn_context)
        results = await dialog_context.continue_dialog()

        if results.status == DialogTurnStatus.Empty:
            await dialog_context.begin_dialog("main_dialog")

        await self.conversation_state.save_changes(turn_context)
        await self.user_state.save_changes(turn_context)

    async def ask_notebook_params_step(self, step_context: WaterfallStepContext):
        prompt_options = PromptOptions(prompt=MessageFactory.text("What can I help you with?"))
        return await step_context.prompt("text_prompt", prompt_options)

    async def trigger_job_step(self, step_context: WaterfallStepContext):
        user_question = step_context.result

        # try:
        # Compute similarity with cached questions
        user_embedding = self.model.encode(user_question, convert_to_tensor=True)
        highest_similarity = 0
        most_similar_query = None
        for cached_message in self.cached_questions:
            cached_question,cached_query = cached_message['question'],cached_message['query']
            cached_embedding = self.model.encode(cached_question, convert_to_tensor=True)
            similarity = util.pytorch_cos_sim(user_embedding, cached_embedding).item()
            print(similarity)

            if similarity >= highest_similarity:
                highest_similarity = similarity
                most_similar_query = cached_query
        print(most_similar_query)
        # Use cached response if similarity threshold is met
        if highest_similarity >= 0.8:
            typing_activity = Activity(type="typing")
            await step_context.context.send_activity(typing_activity)
            query_sql = most_similar_query
            engine_response = return_nlr_for_query(user_question, query_sql, llm_creds, db_creds)

        # # Otherwise, fetch from endpoint
        # else:
        #     typing_activity = Activity(type="typing")
        #     await step_context.context.send_activity(typing_activity)
        #
        #     response = requests.post(
        #         self.endpoint,
        #         json={
        #             "database": self.database,
        #             "query": user_question
        #         },
        #         headers={"Content-Type": "application/json",
        #                  "x-functions-key": self.functions_key}
        #     )
        #
        #     if response.status_code == 200:
        #         output = response.json()
        #         engine_response = output['Engine Response']
        #         query_sql = output['Query SQL']

        else:
            typing_activity = Activity(type="typing")
            await step_context.context.send_activity(typing_activity)

            # try:
            response = requests.post(
                self.endpoint,
                json={
                    "database": self.database,
                    "query": user_question
                },
                headers={
                    "Content-Type": "application/json",
                    "x-functions-key": self.functions_key
                },
                timeout=10
            )

            if response.status_code == 200:
                output = response.json()
                engine_response = output['Engine Response']
                query_sql = output['Query SQL']
            else:
                raise Exception(f"Engine returned {response.status_code} error.")

            # except Exception as e:
            #     logging.error(f"Error calling Engine: {str(e)}")
            #     await step_context.context.send_activity(
            #         MessageFactory.text(
            #             "❌ Sorry, I couldn't process your question right now. The team has been notified.")
            #     )
            #     return await step_context.end_dialog()

        await self.context_accessor.set(step_context.context, (user_question, query_sql))

        await step_context.context.send_activity(
            MessageFactory.text(f"Engine Response: {engine_response}")
            )
        card_content = {
            "type": "AdaptiveCard",
            "body": [
                {
                    "type": "TextBlock",
                    "text": engine_response,
                    "wrap": True
                },
                {
                    "type": "Container",
                    "id": "sqlContainer",
                    "isVisible": False,
                    "items": [
                        {
                            "type": "TextBlock",
                            "text": f"Here is the associated SQL Query: {query_sql}",
                            "wrap": True
                        }
                    ]
                }
            ],
            "actions": [
                {
                    "type": "Action.Submit",
                    "title": "Save Response",
                    "data": {
                        "action": "log_query",
                        "question": user_question,
                        "query": query_sql
                    }
                },
                {
                    "type": "Action.ToggleVisibility",
                    "title": "Show/Hide SQL Query",
                    "targetElements": ["sqlContainer"]
                }
            ],
            "$schema": "http://adaptivecards.io/schemas/adaptive-card.json",
            "version": "1.4"
        }

        adaptive_card = MessageFactory.attachment({
            "contentType": "application/vnd.microsoft.card.adaptive",
            "content": card_content
        })

        await step_context.context.send_activity(adaptive_card)
        # except Exception as e:
        #     logging.error(f"Error triggering job: {str(e)}")
        #     await step_context.context.send_activity(
        #         MessageFactory.text("This question has been logged by the team for review.")
        #     )

        return await step_context.next(None)

    async def ask_another_question_step(self, step_context: WaterfallStepContext):
        prompt_options = PromptOptions(prompt=MessageFactory.text("Do you want to ask another question?"))
        return await step_context.prompt("confirm_prompt", prompt_options)

    async def check_another_question_step(self, step_context: WaterfallStepContext):
        if step_context.result:
            return await step_context.replace_dialog("main_dialog")
        else:
            await step_context.context.send_activity(MessageFactory.text("Okay, thank you!"))
            return await step_context.end_dialog()

    async def publish_to_nats(self, topic: str, message: dict):
        """
        Publishes a message to the specified NATS JetStream stream.
        :param topic: NATS JetStream topic name.
        :param message: The message payload as a dictionary.
        :return: True if successfully published, False otherwise.
        """
        try:
            nc = NATS()
            await nc.connect(
                servers=[NATS_SERVER_URL],
                user=NATS_USERNAME,
                password=NATS_PASSWORD
            )

            # Create JetStream context
            js = JetStreamContext(nc)

            # Publish the message to the JetStream topic (stream)
            await js.publish(topic, json.dumps(message).encode("utf-8"))

            logging.info(f"Message published to JetStream topic '{topic}': {message}")
            await nc.close()

            return True
        except Exception as e:
            logging.error(f"Failed to publish to JetStream topic '{topic}': {str(e)}")
            return False


# Main application setup
app = web.Application()

settings = BotFrameworkAdapterSettings(app_id=APP_ID, app_password=APP_PASSWORD)
adapter = BotFrameworkAdapter(settings)

memory_storage = MemoryStorage()
conversation_state = ConversationState(memory_storage)
user_state = UserState(memory_storage)

# Initialize bot instance
bot = TeamsBot(conversation_state, user_state, api_endpoint=API_ENDPOINT, functions_key=API_KEY, database=DATABASE)


# Define an async startup function to initialize cached questions
async def initialize_bot():
    await bot.initialize_cached_questions(timeout=5)


# Add a route for handling messages
async def messages(req):
    body = await req.json()
    activity = Activity().deserialize(body)
    auth_header = req.headers.get("Authorization", "")

    # Ensure cached questions are initialized before processing activities
    if not bot.cached_questions:
        await bot.initialize_cached_questions(timeout=5)

    response = await adapter.process_activity(activity, auth_header, bot.on_turn)
    if response:
        return web.Response(status=response.status)
    return web.Response(status=201)


# Add the messages route
app.router.add_post("/api/messages", messages)

# Run the app
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Use `app.on_startup` to initialize bot asynchronously before starting the server
    app.on_startup.append(lambda _: initialize_bot())
    web.run_app(app, host="0.0.0.0", port=80)
