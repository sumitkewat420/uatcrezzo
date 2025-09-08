from langgraph.graph import StateGraph, END
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
import requests, json
import uvicorn
from fastapi import FastAPI, Body
from fastapi import FastAPI, HTTPException, BackgroundTasks, APIRouter, Depends, Request, UploadFile, File, Form
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from langchain_google_genai import ChatGoogleGenerativeAI
import google.generativeai as genai
import logging
import re
import uuid
from datetime import datetime
from fastapi import WebSocket, WebSocketDisconnect
from typing import Optional, Dict, Any, List
from langgraph.graph import StateGraph
import asyncio
from langchain_core.memory import BaseMemory
from motor.motor_asyncio import AsyncIOMotorClient
from bson import ObjectId
import os
from bson.errors import InvalidId
from bson.regex import Regex
import sys




# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)


# Create logs directory if it doesn’t exist
if not os.path.exists("logs"):
    os.makedirs("logs")

logging.basicConfig(
    level=logging.INFO,
    handlers=[
        logging.FileHandler("app.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout)  # also UTF-8 on stdout
    ],
    format="%(asctime)s [%(levelname)s] %(message)s"
)

logger = logging.getLogger(__name__)



# FastAPI app
app = FastAPI(title="LCNC App Generator",
              description="API for generating LCNC app blueprints based on app names and selected entities",
              version="1.0.0")


# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


API_KEY = 'AIzaSyDovdpkTA0fw-rsrA_LmQf02YBRI0uO7aM'  # Use singular for clarity
genai.configure(api_key=API_KEY)
model = genai.GenerativeModel('gemini-2.5-flash-lite-preview-06-17')





# Helper functions
def clean_json_response(response_text):
    """ Clean and prepare the JSON response from the AI """
    clean_text = re.sub(r'^```json|```$', '', response_text.strip(), flags=re.MULTILINE).strip()
    json_start = clean_text.find('{')
    json_end = clean_text.rfind('}')
    if json_start >= 0 and json_end > json_start:
        clean_text = clean_text[json_start:json_end+1]
    clean_text = clean_text.strip()
    clean_text = re.sub(r'//.*?($|\n)', '', clean_text)
    clean_text = re.sub(r'/\*.*?\*/', '', clean_text, flags=re.DOTALL)
    open_braces = clean_text.count('{')
    close_braces = clean_text.count('}')
    open_brackets = clean_text.count('[')
    close_brackets = clean_text.count(']')
    if open_braces > close_braces:
        clean_text += '}' * (open_braces - close_braces)
    if open_brackets > close_brackets:
        clean_text += ']' * (open_brackets - close_brackets)
    try:
        return json.loads(clean_text)
    except json.JSONDecodeError as first_error:
        logger.warning(f"First parse attempt failed: {str(first_error)}")
        try:
            clean_text = re.sub(r"(?<![\\])\'", "\"", clean_text)
            clean_text = re.sub(r'(\w+):', r'"\1":', clean_text)
            clean_text = re.sub(r',(\s*[\]}])', r'\1', clean_text)
            return json.loads(clean_text)
        except json.JSONDecodeError as e:
            logger.error(f"JSON Parsing Error: {e}")
            logger.error(f"Problematic JSON excerpt: {clean_text[:500]}...{clean_text[-500:] if len(clean_text) > 1000 else ''}")
            raise





class AppSpecMemory(BaseMemory):
    store: dict = {}

    def __init__(self):
        super().__init__()
        self.store = {}

    def load_memory_variables(self, inputs):
        session_id = inputs.get("session_id")
        return {"app_spec": self.store.get(session_id, {})}

    def save_context(self, inputs, outputs):
        session_id = inputs.get("session_id")
        self.store[session_id] = outputs["app_spec"]

    @property
    def memory_variables(self):
        return ["app_spec"]

    def clear(self):
        """Clear all stored memory."""
        self.store.clear()

    class Config:
        arbitrary_types_allowed = True


# Initialize LangChain memory for app specs
memory = AppSpecMemory()





##########################################################################################################################################################




# ---- State Object ----
class IntentState(dict):
    user_prompt: Optional[str] = None
    metadata: Optional[dict] = None
    apps: Optional[dict] = None
    connections: Optional[dict] = None
    error: Optional[dict] = None


# ---------------- Agent 1 ----------------
async def agent1_node(state: IntentState):
    logger.info("🤖 AGENT 1 - INTENT CLASSIFIER - STARTED")
    logger.info(f"📥 INPUT - User Prompt: {state.get('user_prompt', 'N/A')}")
    start_time = datetime.now()

    prompt = f"""
You are an expert intent classifier for app-building requests. Analyze the complexity and determine how many apps are needed. You can understand the user's intent and classify it into a specific app-building scenario.

User prompt:
{state['user_prompt']}

Rules:
- If the input is INVALID (greetings, gibberish, unrelated, empty, text that do not compose any meaning), return:
{{"Message":"Please provide a valid prompt for intent classification. Describe the app or software you want to build."}}

- If VALID, analyze the request and determine the optimal number of apps needed:

Examples of multi-app scenarios:
- E-commerce/Food delivery (like Zomato, Uber Eats): Customer App, Restaurant/Vendor App, Delivery App, Admin App
- Ride sharing (like Uber): Rider App, Driver App, Admin App  
- Social platforms: User App, Content Creator App, Admin App
- Marketplace: Buyer App, Seller App, Admin App
- Healthcare: Patient App, Doctor App, Admin App
- Education: Student App, Teacher App, Admin App
- You are proficient in understanding short forms of popular apps like CRM, HRMS etc.

Output JSON with appropriate number of apps:
{{
  "project_name": "...",
  "project_description": "...",
  "Domain": "...",
  "Business_Model": "B2B | B2C | B2B2C",
  "total_apps": 2,
  "app_includes": ["Admin App", "Specific App Name 1"]
}}

IMPORTANT: 
- Strictly generate 2 app only where first one is admin always and second one is specific app based on user request/intent
- Derive secondary app from Admin App with same naming convention. Admin app will be master app from which secondary apps will derive their functionalities and data structures.
- Admin app should have visibility and control over sub apps. Admin app may have additional modules and entities that are not present in secondary apps.
- Name apps specifically based on their purpose (not generic "App1", "App2")
- User satisfaction is our first priority so carefully follow user's instruction if provided.
- Always follow the user's instruction if provided. If user provides specific app names, use those names or specific instructions, follow them strictly. 
- Make sure we successfully cater user's request and provide them with the best possible solution. Provide all the details in project description to carry forward to next step so that it will get the intent of user.
"""
    resp = await asyncio.to_thread(model.generate_content, prompt)
    metadata = clean_json_response(resp.text.strip())
    print(resp.usage_metadata)

    end_time = datetime.now()
    processing_time = (end_time - start_time).total_seconds()
    
    # Log Agent 1 Output
    logger.info(f"PROCESSING TIME: {processing_time:.2f} seconds")

    if "Message" in metadata:
        return {"error": metadata, "user_prompt": state["user_prompt"]}

    return {
        "user_prompt": state["user_prompt"],
        "metadata": metadata
    }


# ---------------- Agent 2 ----------------
async def agent2_node(state: IntentState):
    logger.info("🤖 AGENT 2 - APP ARCHITECTURE - STARTED")
    start_time = datetime.now()

    if "error" in state:
        return state

    # Extract app names from metadata
    admin_app_name = state['metadata']['app_includes'][0]  # "Admin App"
    dependent_app_name = state['metadata']['app_includes'][1]  # Second app

    prompt = f"""
Project Metadata: {json.dumps(state['metadata'], indent=2)}

Generate schema for 2 apps with the following strategy:

**STEP 1: Design the ADMIN APP first** - This should be the comprehensive master app with all modules, entities, and fields needed for the entire ecosystem.

**STEP 2: Design the {dependent_app_name}** - This should be derived from the admin app using EXACTLY THE SAME module names, entity names, and field names where applicable. The {dependent_app_name} should be a strcit subset of admin app functionality, but maintain exactly identical naming conventions. This will not have modules, entities, or fields that are not present in the admin app.

**CRITICAL CONSISTENCY RULES:**
- Both apps must share identical names for common modules, entities, and fields
- {dependent_app_name} should use the same core business entities as admin
- Admin app may have additional management modules that don't appear in {dependent_app_name}
- When an entity exists in both apps, field names must be identical
- No extra schema fields should be added - keep original JSON structure

JSON Output Structure:
{{
  "apps": [
    {{
      "app_name": "{admin_app_name}",
      "app_description": "Complete administrative control and management system",
      "app_type": "Private",
      "app_category": "Admin",
      "target_users": "System administrators and managers", 
      "intents": ["CreateEntity", "BuildWorkflow", "GenerateUI", "ManageUserRoles", "SetPermissions"],
      "modules": [
        {{
          "name": "User Management",
          "description": "Complete user administration",
          "intents": ["CreateEntity", "GenerateUI", "ManageUserRoles"],
          "entities": [
            {{
              "name": "User",
              "description": "System users",
              "page": {{
                "name": "User",
                "views": [
                  {{
                    "view": "table",
                    "description": "Table view of all users",
                    "elements": ["name", "email", "role", "status"]
                  }},
                  {{
                    "view": "cards",
                    "description": "Card view of basic user info",
                    "elements": ["name", "email"]
                  }}
                ]
              }},
              "fields": [
                {{"name": "name", "type": "string"}},
                {{"name": "email", "type": "email"}},
                {{"name": "role", "type": "string"}},
                {{"name": "status", "type": "string"}},
                {{"name": "created_at", "type": "datetime"}}
              ]
            }}
          ],
          "workflow": {{
            "name": "User Registration Workflow",
            "trigger": "User signup",
            "action": {{
              "type": "email",
              "recipient": "user.email", 
              "subject": "Welcome",
              "body": "Welcome message"
            }},
            "intent": "BuildWorkflow"
          }}
        }}
      ],
      "theme": {{
        "bgColor": "hsl(210, 20%, 98%)",
        "textColor": "hsl(210, 20%, 20%)",
        "headingColor": "hsl(210, 30%, 15%)",
        "sidebarbgColor": "hsl(210, 25%, 95%)",
        "sidebartextColor": "hsl(210, 20%, 30%)",
        "tableBg": "hsl(210, 15%, 97%)",
        "tableText": "hsl(210, 20%, 25%)",
        "tableOuterBg": "hsl(210, 10%, 99%)"
      }}
    }},
    {{
      "app_name": "{dependent_app_name}",
      "app_description": "User-facing application for {dependent_app_name.lower()}",
      "app_type": "Public",
      "app_category": "User",
      "target_users": "End users",
      "intents": ["CreateEntity", "BuildWorkflow", "GenerateUI"],
      "modules": [
        {{
          "name": "User Management", 
          "description": "Basic user profile management",
          "intents": ["CreateEntity", "GenerateUI"],
          "entities": [
            {{
              "name": "User",
              "description": "User profiles",
              "page": {{
                "name": "User",
                "views": [
                  {{
                    "view": "table",
                    "description": "Table view of all users",
                    "elements": ["name", "email", "address"]
                  }}
                ]
              }},
              "fields": [
                {{"name": "name", "type": "string"}},
                {{"name": "email", "type": "email"}},
                {{"name": "created_at", "type": "datetime"}}
              ]
            }}
          ],
          "workflow": {{
            "name": "User Registration Workflow",
            "trigger": "User signup",
            "action": {{
              "type": "email",
              "recipient": "user.email",
              "subject": "Welcome", 
              "body": "Welcome message"
            }},
            "intent": "BuildWorkflow"
          }}
        }}
      ],
      "theme": {{
        "bgColor": "hsl(210, 20%, 98%)",
        "textColor": "hsl(210, 20%, 20%)", 
        "headingColor": "hsl(210, 30%, 15%)",
        "sidebarbgColor": "hsl(210, 25%, 95%)",
        "sidebartextColor": "hsl(210, 20%, 30%)",
        "tableBg": "hsl(210, 15%, 97%)",
        "tableText": "hsl(210, 20%, 25%)",
        "tableOuterBg": "hsl(210, 10%, 99%)"
      }}
    }}
  ]
}}

list of available views: table, cards, kanban, calender, gallery, tree and document viewer

**GENERATION STRATEGY:**
1. First design admin app with all comprehensive modules and entities
2. For {dependent_app_name}, reuse the EXACT same entity and field names from admin app. Do not include any new entities or fields that are not present in the admin app.
3. {dependent_app_name} may have fewer fields per entity or fewer modules, but names must match
4. Both apps should share core business entities but admin has additional management entities
5. Every module must have at least one entity and every entity must have at least 3 fields.
6. Analyze user prompts to apply a relevant app theme. For brand-specific requests like "Zomato clone, swiggy clone, instagram clone" replicate the brand's core colors; for general app types like "HRMS, CRM, Inventory management, billing software, ERP software" choose a professional, context-appropriate palette.
7. Design and implement intelligent workflows that simplify complex user journeys, automate repetitive tasks, and ensure seamless data flow to deliver a highly intuitive and personalized user experience.
8. An entity will be shown on a page with the same name as the entity. For example, entity "User" will be shown on page "User".
9. Each entity will always have **one `page` object**, but inside that page it can contain **multiple `views` (table, cards, kanban, etc.)**. These views represent different tabs for how the same entity’s fields are displayed. 


Return ONLY valid JSON with no extra schema fields.
"""



    resp = await asyncio.to_thread(model.generate_content, prompt)
    apps_data = clean_json_response(resp.text.strip())
    print(resp.usage_metadata)

    end_time = datetime.now()
    processing_time = (end_time - start_time).total_seconds()
    logger.info(f"⚡ PROCESSING TIME: {processing_time:.2f} seconds")

    return {
        "user_prompt": state["user_prompt"],
        "metadata": state["metadata"],
        "apps": apps_data
    }


# ---------------- Agent 3 ----------------
async def agent3_node(state: IntentState):
    logger.info("🤖 AGENT 3 - Connection map - STARTED")
    start_time = datetime.now()

    if "error" in state:
        return state

    prompt = f"""
Project Name: {state['metadata']['project_name']}
Apps: {json.dumps(state['apps'], indent=2)}

You are an ecosystem architect. Based on the app schema, generate the following:

{{
  "entity_relationships": [
    {{
      "from_entity": "User",
      "to_entity": "Order",
      "relationship_type": "one-to-many",
      "description": "User can place multiple orders"
    }}
  ],
  "field_relationships": [
    {{
      "from_field": "Order.user_id",
      "to_field": "User.id",
      "relationship_type": "lookup",
      "description": "Each order has a user_id which references the user"
    }},
    {{
      "from_field": "Product.categories",
      "to_field": "Category.id",
      "relationship_type": "multilookup",
      "description": "A product can belong to multiple categories"
    }}
  ],
  "inter_app_connections": [
    {{
      "from_app": "Restaurant App",
      "to_app": "Delivery App",
      "connection_type": "API",
      "data_flow": "When restaurant confirms an order, delivery app is notified via webhook"
    }},
    {{
      "from_app": "Admin App",
      "to_app": "All Apps",
      "connection_type": "Database + API",
      "data_flow": "Admin can monitor, edit, and control all activities across apps"
    }}
  ],
  "suggestions": [
    "Would you like to include a real-time order tracking feature, with live updates on the delivery status?",
    "Should I implement a personalized recommendation engine that suggests restaurants and dishes based on a user's past orders and preferences?"
    "Would you like to add social features such as sharing reviews, curating favorite restaurant lists, or recommending dishes to friends?"
  ],
  "Preview": "This ecosystem includes interconnected apps with user flow from placing orders to delivery. Admin App acts as a super-admin dashboard, monitoring and controlling all subsystems. Field-level lookups like Order.user_id to User.id and Product.categories to Category.id ensure relational consistency and enable seamless filtering and access control."
}}

Instructions:
- Add relevant field-level relationships (`lookup`, `multilookup`) where applicable.
- Derive secondary app from Admin App with same naming convention. Admin app will be master app from which secondary apps will derive their functionalities and data structures.
- Admin app should have visibility and control over sub apps. Admin app may have additional modules and entities that are not present in secondary apps.
- Suggestions only 3 but should sounds requestfull that helps improve app outcomes. But keep in simple language. It should be related to the whole project ecosystem. It should suggest things which user can do to improve the project outcome and functionality.
- Preview should be a natural description of the whole ecosystem, not just technical jargon. This should be a high-level overview that anyone can understand.
- Output valid JSON only
"""

    resp = await asyncio.to_thread(model.generate_content, prompt)
    connections_data = clean_json_response(resp.text.strip())
    print(resp.usage_metadata)


    end_time = datetime.now()
    processing_time = (end_time - start_time).total_seconds()
    
    # Log Agent 1 Output
    logger.info(f"PROCESSING TIME: {processing_time:.2f} seconds")

    return {
        "user_prompt": state["user_prompt"],
        "metadata": state["metadata"],
        "apps": state["apps"],
        "connections": connections_data
    }


# ---- Merge Results ----
def merge_results(state):
    if "error" in state:
        return state["error"]

    # Extract apps array from the apps object
    apps_list = state["apps"].get("apps", []) if isinstance(state["apps"], dict) else state["apps"]

    return {
        **state["metadata"],
        "apps": apps_list,
        **state["connections"]
    }


# ---- LangGraph Setup ----
graph = StateGraph(IntentState)
graph.add_node("Agent1", agent1_node)
graph.add_node("Agent2", agent2_node)
graph.add_node("Agent3", agent3_node)

graph.add_edge("Agent1", "Agent2")
graph.add_edge("Agent2", "Agent3")
graph.set_entry_point("Agent1")
graph.set_finish_point("Agent3")


# ---- Compile Graph ----
app_graph = graph.compile()


@app.websocket("/ws/analyze-intent-classifier")
async def websocket_intent_classifier(websocket: WebSocket):
    await websocket.accept()
    session_id = str(uuid.uuid4())

    logger.info(f"🌐 WEBSOCKET SESSION STARTED - ID: {session_id}")

    try:
        # 1. Receive user prompt
        data = await websocket.receive_json()
        user_prompt = data.get("prompt")

        if not user_prompt:
            await websocket.send_json({
                "event": "error",
                "message": "Prompt is required"
            })
            await websocket.close()
            return

        await websocket.send_json({
            "message": "Understanding Your Vision\n\nI'm analyzing your request to understand exactly what you want to build. This includes identifying the project scope, domain, business model, and determining how many apps your ecosystem will need.",
            "status": "initializing"
        })
        logger.info("📤 WEBSOCKET - Sent welcome message to client")
        
        total_start_time = datetime.now()  # Start tracking total time
        logger.info(f"🌐 WEBSOCKET SESSION STARTED - ID: {session_id}")
        # 2. Agent 1 - Intent Classification
        await websocket.send_json({
            "event": "agent1_start",
            "status": "analyzing_intent"
        })
        
        state1 = await agent1_node({"user_prompt": user_prompt})
        
        if "error" in state1:
            logger.error(f"❌ WEBSOCKET - Agent 1 failed: {state1['error']['Message']}")
            await websocket.send_json({"event": "error", "message": state1["error"]["Message"]})
            await websocket.close()
            return
        
        # Create a descriptive message about what was built
        project_name = state1["metadata"].get("project_name", "Your Project")
        total_apps = state1["metadata"].get("total_apps", 0)
        app_includes = ", ".join(state1["metadata"].get("app_includes", []))
        domain = state1["metadata"].get("Domain", "")
        business_model = state1["metadata"].get("Business_Model", "")
        
        await websocket.send_json({
            "event": "agent1_complete", 
            "data": state1["metadata"],
            "processing": f"Your prompt is successfully turned into an app requirement",
            "status": "intent_complete"
        })

        # 3. Agent 2 - App Architecture
        await websocket.send_json({
            "event": "agent2_start",
            "processing": f"Building app architecture",
            "status": "building_architecture"
        })
        
        state2 = await agent2_node(state1)
        
        # Extract information about what was built
        apps_data = state2["apps"]
        apps_list = apps_data.get("apps", []) if isinstance(apps_data, dict) else apps_data
        
        # Create summary of what was built
        app_summaries = []
        total_modules = 0
        total_entities = 0
        
        for app in apps_list:
            modules_count = len(app.get("modules", []))
            entities_count = sum(len(module.get("entities", [])) for module in app.get("modules", []))
            total_modules += modules_count
            total_entities += entities_count
            app_summaries.append(f"• **{app.get('app_name', 'Unknown App')}**: {modules_count} modules, {entities_count} entities")
        
        apps_summary = "\n".join(app_summaries)
        
        await websocket.send_json({
            "event": "agent2_complete", 
            "data": state2["apps"],
            "processing": f"Your app architecture is completed",
            "status": "architecture_complete"
        })

        # 4. Agent 3 - Ecosystem Connections
        await websocket.send_json({
            "event": "agent3_start",
            "processing": f"Building app ecosystem",
            "status": "connecting_ecosystem"
        })
        
        state3 = await agent3_node(state2)
        
        # Extract connection information
        connections_data = state3["connections"]
        entity_relationships = len(connections_data.get("entity_relationships", []))
        field_relationships = len(connections_data.get("field_relationships", []))
        inter_app_connections = len(connections_data.get("inter_app_connections", []))
        suggestions_count = len(connections_data.get("suggestions", []))
        
        await websocket.send_json({
            "event": "agent3_complete", 
            "data": state3["connections"],
            "processing": f"Your app ecosystem is completed",
            "status": "ecosystem_complete"
        })


        # 5. Calculate total time and send final result
        total_end_time = datetime.now()
        total_processing_time = (total_end_time - total_start_time).total_seconds()
        logger.info(f"⏱ TOTAL PROCESSING TIME for {project_name}: {total_processing_time:.2f} seconds")


        # 5. Final Result
        final_json = merge_results(state3)
        await websocket.send_json({
            "session_id": session_id,
            "app_spec": final_json,
            "message": f"{project_name} Congratulations! Your complete app ecosystem has been successfully designed and is ready for development. You now have a comprehensive blueprint with {len(apps_list)} fully-architected applications, complete with modules, entities, workflows, and seamless integrations. Ready to bring your vision to life!",
            "status": "complete"
        })

        await websocket.close()

    except WebSocketDisconnect:
        print("🔌 Client disconnected")

    except Exception as e:
        await websocket.send_json({
            "event": "error",
            "message": f"Internal error: {str(e)}"
        })
        await websocket.close()



############################################### edit code ##############################################


#mondodb connection
MONGO_URI = "mongodb+srv://adarsh:7iRet8vPegtpUiCO@adarsh.aphshmj.mongodb.net/adarshdb?retryWrites=true&w=majority"

client = AsyncIOMotorClient(MONGO_URI)

#gemin api key 
GEMINI_API_KEY = "AIzaSyBZDHK4gGC4QGG4HK_4Qq3JbGhT8Kd2tS8"
genai.configure(api_key=GEMINI_API_KEY)

#pydantic models
class EditRequest(BaseModel):
    org_id: str
    app_id: str
    prompt: str

#helper functions
def _now() -> datetime:
    return datetime.utcnow()
#[for datetime]

def normalize(s: str) -> str:
    return s.strip().lower() if s else ""
#[stip() it removes whitespaces from end and star, lower - it conerts all into lowercases]


async def get_app(db, app_id: str) -> Dict[str,Any]:
    app_doc = await db["apps"].find_one({"_id": ObjectId(app_id)})
    if not app_doc:
        raise HTTPException(status_code=404, detail="App not found in their collection")
    return app_doc


async def find_entity_by_name(db,entity_ids: List[str],entity_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Finds an entity by name inside the provided entity_ids.
    Strict: entity_name is mandatory.
    """
    entities_col = db["entities"]

    if not entity_name:
        raise HTTPException(400, "Entity name is required. Please specify the entity.")

    # # Normalize using shared function
    # name_norm = normalize(entity_name)

    # Search entity only in the provided entity_ids
    for eid in entity_ids:
        try:
            query_id = ObjectId(eid)
        except InvalidId:
            query_id = eid

        entity = await entities_col.find_one({
            "_id": query_id,
            "name": {"$regex": f"^{entity_name}$", "$options": "i"}
            # "normalized_name": name_norm
        })

        if entity:
            return entity

    raise HTTPException(404, f"Entity '{entity_name}' not found in this app.")


#field operations
async def add_field(db, app_id: str, entity_doc: dict, fields: List[Dict[str, Any]]):
    form_elements = db["form_elements"]
    entities = db["entities"]
    pages = db["pages"]

    if not fields:
        raise HTTPException(400, "No fields provided")

    #  Ensure entity name is always present
    if "name" not in entity_doc or not entity_doc["name"]:
        raise HTTPException(400, 
            "Entity name is required. Please specify the entity where the field should be added."
        )

    # Normalize entity name (lowercase, no spaces)
    entity_name_norm = entity_doc["name"].replace(" ", "").lower()

    created_ids = []
    for field_data in fields:
        #  Find how many fields already exist for this entity
        existing_count = await form_elements.count_documents({"entityId": str(entity_doc["_id"])})
        next_index = existing_count + 1  # ensures continuous numbering

        #  Generate field_id in your desired format
        field_id = f"{app_id}-{entity_name_norm}-{field_data['type']}-{next_index}"

        #  Build field document in your required structure
        field_doc = {
            "id": field_id,
            "control": field_data.get("control", "text"),  # default = text
            "type": field_data["type"],                    # e.g., "string", "uuid"
            "entityId": str(entity_doc["_id"]),
            "properties": {
                "displayName": field_data.get("displayName", field_data["name"]),
                "options": field_data.get("options", []),
                "required": field_data.get("required", False),
                "visibility": field_data.get("visibility", True),
            },
            "formElementIds": [],
            "__v": 0,
            "createdAt": _now(),
            "updatedAt": _now(),
        }

        #  Insert into form_elements
        result = await form_elements.insert_one(field_doc)

        #  Add field reference to entity
        await entities.update_one(
            {"_id": entity_doc["_id"]},
            {"$push": {"form_schema": result.inserted_id}}
        )

        await entities.update_one(
            {"_id": entity_doc["_id"], "form_schema.Type": "Kanban"},
            {"$push": {"form_schema.$.elements": result.inserted_id}}
        )
        await entities.update_one(
            {"_id": entity_doc["_id"], "form_schema.Type": "Table"},
            {"$push": {"form_schema.$.elements": result.inserted_id}}
        )


        created_ids.append(field_id)

    return {"message": "Field(s) added to entity and its pages", "fieldIds": created_ids}



async def update_field(db, entity_doc: dict, field_name: str, updates: dict):
    """
    Update multiple properties of a field.
    updates can contain: type, control, displayName, options, required, visibility
    """
    form_elements = db["form_elements"]

    # Find the field
    field_doc = await form_elements.find_one({
        "entityId": str(entity_doc["_id"]),
        "properties.displayName": {"$regex": f"^{field_name}$", "$options": "i"}
    })
    if not field_doc:
        raise HTTPException(404, f"Field '{field_name}' not found.")

    update_payload = {"updatedAt": _now()}


    # Rename field (new display name)
    if "new_display_name" in updates:
        props = field_doc.get("properties", {})
        props["displayName"] = updates["new_display_name"]
        update_payload["properties"] = props

    # Update type and id if type changed
    if "type" in updates:
        update_payload["type"] = updates["type"]
        old_id_parts = field_doc["id"].split("-")
        if len(old_id_parts) >= 4:
            old_id_parts[2] = updates["type"]
            update_payload["id"] = "-".join(old_id_parts)

    # Update control
    if "control" in updates:
        update_payload["control"] = updates["control"]

    # Update other properties
    for key in ["options", "required", "visibility"]:
        if key in updates:
            props = update_payload.get("properties", field_doc.get("properties", {}))
            props[key] = updates[key]
            update_payload["properties"] = props

    # Apply update
    await form_elements.update_one({"_id": field_doc["_id"]}, {"$set": update_payload})

    return{
        "status": "success",
        "message": "Your "
        "Field updated",
        "fieldId": update_payload.get("id", field_doc["id"])
    }


async def delete_field(db, entity_doc: dict, field_name: str):
    form_elements = db["form_elements"]
    entities = db["entities"]
    pages = db["pages"]

    # Find the field by entity and displayName
    field = await form_elements.find_one({
        "entityId": str(entity_doc["_id"]),
        "properties.displayName": {"$regex": f"^{field_name}$", "$options": "i"}
    })

    if not field:
        raise HTTPException(404, detail=f"Field '{field_name}' not found.")

    # Delete the field
    await form_elements.delete_one({"_id": field["_id"]})

    # Remove reference from entity
    await entities.update_one(
        {"_id": entity_doc["_id"]},
        {"$pull": {"form_schema": field["_id"]}}
    )

    # Remove reference from all pages under this entity
    await pages.update_many(
        {"parentId": str(entity_doc["_id"])},
        {"$pull": {"formSchema": field["_id"]}}
    )

    return {
        "status": "success",
        "message": f"Field '{field_name}' deleted from entity and its pages",
        "fieldId": field.get("id")
    }


# ENTITY Operations (auto page + navigation)

# async def add_entity(db, app_id: str, entity_name: str, description: str = ""):
async def add_entity(db, app_id: str, entity_name: str, description: str = "", module: str = None):
    apps_col = db["apps"]
    entities = db["entities"]
    pages = db["pages"]

    app = await apps_col.find_one({"_id": ObjectId(app_id)})
    if not app:
        raise HTTPException(404, "App not found")

    # Create entity
    entity_doc = {
        "name": entity_name,
        "description": description,
        "form_schema": [],
        "pages": [],
        "createdAt": _now(),
        "updatedAt": _now()
    }
    result = await entities.insert_one(entity_doc)
    entity_id = str(result.inserted_id)

    # Attach entity to app
    await apps_col.update_one({"_id": app["_id"]}, {"$push": {"entities": result.inserted_id}})

    # Create default page for this entity
    page_doc = {
        "name": f"{entity_name} Page",
        "description": f"Default page for {entity_name}",
        "type": "BASE",
        "parentId": entity_id,
        "formSchema": [],
        "createdAt": _now(),
        "updatedAt": _now()
    }
    page_result = await pages.insert_one(page_doc)

    # Link page back to entity
    await entities.update_one(
        {"_id": result.inserted_id},
        {"$push": {"pages": page_result.inserted_id}}
    )
    # Decide module name → use provided module, else entity_name
    module_name = module if module else entity_name

    # Also add a navigation entry (auto link under a module)
    nav_item = {
        "module": module_name,
        "items": [
            {
                "name": entity_name,
                "page": str(page_result.inserted_id),
                "type": "BASE",
                "iconName": ""
            }
        ]
    }
    nav = app.get("navigation", [])
    nav.append(nav_item)

    await apps_col.update_one(
        {"_id": app["_id"]},
        {"$set": {"navigation": nav, "updatedAt": _now()}}
    )

    return {
        "message": "Entity + default page + nav created",
        "entityId": entity_id,
        "pageId": str(page_result.inserted_id),
        "module": module_name
    }



async def delete_entity(db, app_id: str, entity_name: str):
    apps_col = db["apps"]
    entities_col = db["entities"]
    pages_col = db["pages"]

    app = await apps_col.find_one({"_id": ObjectId(app_id)})
    if not app:
        raise HTTPException(404, "App not found")

    entity = await entities_col.find_one({"name": entity_name})
    if not entity:
        raise HTTPException(404, "Entity not found")

    entity_id = str(entity["_id"])

    # 1. Delete all pages of this entity
    pages_cursor = pages_col.find({"parentId": entity_id})
    async for page in pages_cursor:
        await pages_col.delete_one({"_id": page["_id"]})

        # Remove from app.pages + navigation
        await apps_col.update_one(
            {"_id": ObjectId(app_id)},
            {
                "$pull": {"pages": str(page["_id"])},
                "$pull": {"navigation.$[].items": {"page": str(page["_id"])}}
            }
        )

    # 2. Delete entity itself
    await entities_col.delete_one({"_id": entity["_id"]})

    # 3. Detach entity from app
    await apps_col.update_one(
        {"_id": ObjectId(app_id)},
        {"$pull": {"entities": entity_id}}
    )

    return {"message": "Entity + its pages + navigation links deleted"}


# --- Rename Entity + Auto Update Navigation

async def rename_entity(db, app_id: str, entity_name: str, new_name: str):
    apps_col = db["apps"]
    entities_col = db["entities"]

    # 1. Find entity by name
    entity = await entities_col.find_one({"name": {"$regex": f"^{entity_name}$", "$options": "i"}})
    if not entity:
        raise HTTPException(404, f"Entity '{entity_name}' not found")

    old_name = entity["name"]
    pages = entity.get("pages", [])

    # 2. Update entity name
    await entities_col.update_one(
        {"_id": entity["_id"]},
        {"$set": {"name": new_name, "updatedAt": _now()}}
    )

    # 3. Auto update navigation items linked to this entity’s pages
    app_doc = await apps_col.find_one({"_id": ObjectId(app_id)})
    if not app_doc:
        raise HTTPException(404, "App not found")

    nav = app_doc.get("navigation", [])
    updated = False
    for module in nav:
        for item in module.get("items", []):
            if str(item.get("page")) in [str(p) for p in pages]:
                item["name"] = new_name
                updated = True

    if updated:
        await apps_col.update_one(
            {"_id": ObjectId(app_id)},
            {"$set": {"navigation": nav, "updatedAt": _now()}}
        )

    return {
        "status": "success",
        "old_name": old_name,
        "new_name": new_name,
        "nav_updated": updated
    }

# APP Operations
async def rename_app(db, app_id: str, new_name: str):
    result = await db.apps.update_one(
        {"_id": ObjectId(app_id)},
        {"$set": {"name": new_name, "updatedAt": _now()}}
    )
    if result.modified_count == 0:
        return {"status": "failed", "message": "App not found or name unchanged"}
    return {"status": "success", "message": f"App renamed to {new_name}"}

async def update_app_metadata(db, app_id, key, value):
    apps_col = db["apps"]

    # Map keys properly
    if key.lower() == "theme":
        normalized_key = "Theme"   # top-level Theme
        # remove accidental metadata.theme if it exists
        await apps_col.update_one(
            {"_id": ObjectId(app_id)},
            {"$unset": {"metadata.theme": ""}}
        )
    elif key == "project_name":
        normalized_key = "metadata.project_name"
    else:
        normalized_key = key

    # Apply update
    await apps_col.update_one(
        {"_id": ObjectId(app_id)},
        {"$set": {normalized_key: value, "updatedAt": _now()}}
    )
    return {"status": "success", "updated": {normalized_key: value}}

# Navigation Operations
async def add_module(db, app_id: str, module_name: str, items: List[Dict[str, Any]]):
    apps_col = db["apps"]
    app_doc = await apps_col.find_one({"_id": ObjectId(app_id)})
    if not app_doc:
        raise HTTPException(status_code=404, detail="App not found")

    nav = app_doc.get("navigation", [])
    for m in nav:
        if normalize(m.get("module")) == normalize(module_name):
            return {"status": "noop", "message": f"Module '{module_name}' already exists."}

    nav.append({"module": module_name, "items": items})
    await apps_col.update_one(
        {"_id": ObjectId(app_id)},
        {"$set": {"navigation": nav, "updatedAt": _now()}}
    )
    return {"status": "success", "module_added": module_name}


async def update_module(db, app_id: str, module_name: str, items: List[Dict[str, Any]]):
    apps_col = db["apps"]
    app_doc = await apps_col.find_one({"_id": ObjectId(app_id)})
    if not app_doc:
        raise HTTPException(status_code=404, detail="App not found")

    nav = app_doc.get("navigation", [])
    updated = False
    for m in nav:
        if normalize(m.get("module")) == normalize(module_name):
            m["items"] = items
            updated = True
    if not updated:
        raise HTTPException(status_code=404, detail=f"Module '{module_name}' not found.")

    await apps_col.update_one(
        {"_id": ObjectId(app_id)},
        {"$set": {"navigation": nav, "updatedAt": _now()}}
    )
    return {"status": "success", "module_updated": module_name}

async def delete_module(db, app_id: str, module_name: str):
    apps_col = db["apps"]
    app_doc = await apps_col.find_one({"_id": ObjectId(app_id)})
    if not app_doc:
        raise HTTPException(status_code=404, detail="App not found")

    nav = app_doc.get("navigation", [])
    new_nav = [m for m in nav if normalize(m.get("module")) != normalize(module_name)]
    if len(new_nav) == len(nav):
        raise HTTPException(status_code=404, detail=f"Module '{module_name}' not found.")

    await apps_col.update_one(
        {"_id": ObjectId(app_id)},
        {"$set": {"navigation": new_nav, "updatedAt": _now()}}
    )
    return {"status": "success", "deleted_module": module_name}

# ---------------------------
# item inside Navigation Operations
# ---------------------------
async def add_module_item(db, app_id: str, module: str, item: Dict[str, Any]):
    apps_col = db["apps"]
    app_doc = await apps_col.find_one({"_id": ObjectId(app_id)})
    if not app_doc:
        raise HTTPException(status_code=404, detail="App not found")

    nav = app_doc.get("navigation", [])
    for m in nav:
        if normalize(m.get("module")) == normalize(module):
            # check if item already exists
            for existing in m["items"]:
                if normalize(existing["name"]) == normalize(item["name"]):
                    return {"status": "noop", "message": f"Item '{item['name']}' already exists in {module}"}
            m["items"].append(item)
            await apps_col.update_one(
                {"_id": ObjectId(app_id)},
                {"$set": {"navigation": nav, "updatedAt": _now()}}
            )
            return {"status": "success", "added_item": item, "module": module}

    raise HTTPException(status_code=404, detail=f"Module '{module}' not found")

async def delete_module_item(db, app_id: str, module: str, item_name: str):
    apps_col = db["apps"]
    app_doc = await apps_col.find_one({"_id": ObjectId(app_id)})
    if not app_doc:
        raise HTTPException(status_code=404, detail="App not found")

    nav = app_doc.get("navigation", [])
    for m in nav:
        if normalize(m.get("module")) == normalize(module):
            # filter items
            new_items = [i for i in m["items"] if normalize(i["name"]) != normalize(item_name)]
            if len(new_items) == len(m["items"]):
                raise HTTPException(status_code=404, detail=f"Item '{item_name}' not found in module '{module}'")
            m["items"] = new_items
            await apps_col.update_one(
                {"_id": ObjectId(app_id)},
                {"$set": {"navigation": nav, "updatedAt": _now()}}
            )
            return {"status": "success", "deleted_item": item_name, "module": module}

    raise HTTPException(status_code=404, detail=f"Module '{module}' not found")

async def update_module_item(db, app_id: str, module: str, item_name: str, new_item: Dict[str, Any]):
    apps_col = db["apps"]
    app_doc = await apps_col.find_one({"_id": ObjectId(app_id)})
    if not app_doc:
        raise HTTPException(status_code=404, detail="App not found")

    nav = app_doc.get("navigation", [])
    for m in nav:
        if normalize(m.get("module")) == normalize(module):
            for i in m["items"]:
                if normalize(i["name"]) == normalize(item_name):
                    # update fields
                    i.update(new_item)
                    await apps_col.update_one(
                        {"_id": ObjectId(app_id)},
                        {"$set": {"navigation": nav, "updatedAt": _now()}}
                    )
                    return {"status": "success", "updated_item": new_item, "module": module}
            raise HTTPException(status_code=404, detail=f"Item '{item_name}' not found in module '{module}'")

    raise HTTPException(status_code=404, detail=f"Module '{module}' not found")

# --- Rename only navigation item (doesn't affect entity/page name)
async def rename_nav_item(db, app_id: str, page_id: str, new_name: str):
    apps_col = db["apps"]
    app_doc = await apps_col.find_one({"_id": ObjectId(app_id)})
    if not app_doc:
        raise HTTPException(404, "App not found")

    nav = app_doc.get("navigation", [])
    updated = False
    for module in nav:
        for item in module.get("items", []):
            if str(item.get("page")) == str(page_id):
                item["name"] = new_name
                updated = True
    if not updated:
        raise HTTPException(404, "Navigation item not found")

    await apps_col.update_one(
        {"_id": ObjectId(app_id)},
        {"$set": {"navigation": nav, "updatedAt": _now()}}
    )
    return {"status": "success", "renamed_to": new_name, "pageId": page_id}

# ---------------------------
# Page Operations
# ---------------------------
async def add_page(db, app_id, page_name, description="", type="BASE", parent_id=None, module=None):
    pages_col = db["pages"]
    apps_col = db["apps"]

    # Create the page
    new_page = {
        "name": page_name,
        "description": description,
        "type": type,
        "parentId": parent_id,
        "createdAt": _now(),
        "updatedAt": _now()
    }
    result = await pages_col.insert_one(new_page)
    page_id = str(result.inserted_id)

    # If module is provided, also update navigation
    if module:
        app_doc = await apps_col.find_one({"_id": ObjectId(app_id)})
        if not app_doc:
            raise HTTPException(status_code=404, detail="App not found")

        nav = app_doc.get("navigation", [])
        updated = False
        for m in nav:
            if normalize(m.get("module")) == normalize(module):
                m.setdefault("items", []).append({
                    "name": page_name,
                    "page": page_id,
                    "type": type
                })
                updated = True
        if not updated:
            nav.append({
                "module": module,
                "items": [{
                    "name": page_name,
                    "page": page_id,
                    "type": type
                }]
            })

        await apps_col.update_one(
            {"_id": ObjectId(app_id)},
            {"$set": {"navigation": nav, "updatedAt": _now()}}
        )

    return {"status": "success", "page_id": page_id}

async def update_page(
    db,
    app_id: str,
    page_identifier: str,
    new_page_name: str = None,
    description: str = None,
    type: str = None,
    parent_id: str = None
):
    pages_col = db["pages"]
    apps_col = db["apps"]

    # Try to resolve page_identifier as ObjectId, else treat it as name
    try:
        query = {"_id": ObjectId(page_identifier)}
    except Exception:
        query = {"name": Regex(f"^{page_identifier}$", "i")}

    page_doc = await pages_col.find_one(query)
    if not page_doc:
        raise HTTPException(status_code=404, detail="Page not found")

    # Collect fields to update
    update_fields = {}
    if new_page_name:
        update_fields["name"] = new_page_name
    if description:
        update_fields["description"] = description
    if type:
        update_fields["type"] = type
    if parent_id:
        try:
            update_fields["parentId"] = ObjectId(parent_id)
        except Exception:
            update_fields["parentId"] = parent_id

    if not update_fields:
        return {"status": "noop", "message": "No updates provided"}

    update_fields["updatedAt"] = _now()

    # Update the page itself
    await pages_col.update_one({"_id": page_doc["_id"]}, {"$set": update_fields})

    # Now sync navigation entries if the page is referenced
    app_doc = await apps_col.find_one({"_id": ObjectId(app_id)})
    if not app_doc:
        raise HTTPException(status_code=404, detail="App not found")

    nav = app_doc.get("navigation", [])
    updated = False
    for module in nav:
        for item in module.get("items", []):
            if str(item.get("page")) == str(page_doc["_id"]):
                if new_page_name:
                    item["name"] = new_page_name
                if type:
                    item["type"] = type
                updated = True

    if updated:
        await apps_col.update_one(
            {"_id": ObjectId(app_id)},
            {"$set": {"navigation": nav, "updatedAt": _now()}}
        )

    return {
        "status": "success",
        "page_id": str(page_doc["_id"]),
        "updates": update_fields,
        "nav_updated": updated
    }

async def delete_page(db, app_id, page_identifier):
    pages_col = db["pages"]
    apps_col = db["apps"]

    page_doc = None
    try:
        # If it's a valid ObjectId
        page_doc = await pages_col.find_one({"_id": ObjectId(page_identifier)})
    except Exception:
        # If it's a name instead of ObjectId
        page_doc = await pages_col.find_one({"name": page_identifier})

    if not page_doc:
        raise HTTPException(status_code=404, detail="Page not found")

    page_id = page_doc["_id"]

    # Delete the page
    await pages_col.delete_one({"_id": page_id})

    # Also remove references from app.navigation
    await apps_col.update_one(
        {"_id": ObjectId(app_id)},
        {"$pull": {"navigation.$[].items": {"page": str(page_id)}}}
    )

    return {"status": "success", "deleted_page": str(page_id)}

async def ai_parse_prompt(prompt: str) -> Dict[str, Any]:
    system_prompt = f"""
You are a parser that converts user instructions 
about database schema changes into structured JSON.

-IMPORTANT: Understand the user input and provide one of these functions based on the intent.

Allowed actions: 
- add_field, update_field, delete_field
- add_entity, delete_entity, rename_entity
- rename_app, update_app_metadata
- update_navigation, update_page
- add_module, update_module, delete_module
- add_module_item, delete_module_item, update_module_item
- add_page, update_page, delete_page

Rules:
- Respond ONLY with valid JSON (no markdown, no explanation).
- Always include "fields" array (can be empty if not relevant).
- If type missing, guess default:
    - name/title/description → string
    - age/count/number → integer
    - date/dob → date
    - price/salary → float
    - else string
- If the action is "add_entity", you MUST always extract a proper string for "entity" and "description".
- If the action is "add_page", you MUST always include the "entity" under which this page should be created.
- For "update_app_metadata", include the field name in "metadata_field" and new value in "new_value".
- For "update_navigation", include "module" and "items".
- For "update_page", include "page" and either "new_page_name" or "new_description".
- For theme changes, always use "Theme" (capital T).
- For project name, always use "metadata.project_name".
- For app name , always use "name".
- If the instruction mentions "module" or "navigation", always use add_module / update_module / delete_module.
- If the instruction mentions "entity", then use add_entity / delete_entity / rename_entity.
- If the instruction mentions "page", then use add_page / update_page / delete_page.
- For add_page, always include "page_name" as the name of the new page.
- For "add_entity", always include both "entity" and "description" (if given). If description not given, set it as null.
- For "update_field", if the user says "rename field X to Y", set "field" = X and "new_display_name" = Y.




Strict JSON format:
{{
  "action": "<action_name>",
  "entity": "<entity_name or ''>",
  "description": "<description or null>",
  "field": "<field_name or null>",
  "new_type": "<type or null>",
  "new_entity_name": "<new_name or null>",
  "new_app_name": "<new_name or null>",
  "metadata_field": "<field_name or null>",
  "new_value": "<value or null>",
  "module": "<module_name or null>",
  "items": [
      {{"name": "<item_name>", "page": "<page_id or null>", "type": "<BASE/FORM/etc>"}}
  ],
  "page": "<page_id or page_name or null>",
  "new_page_name": "<new_page_name or null>",
  "page_name": "<page_name or null>",
  "new_description": "<new_description or null>",
  "fields": [
      {{"name": "<field_name>", "type": "<field_type>"}}
  ]
}}

# Examples:

User: "Add a new field age:number in entity Student"
Response:
{{"action": "add_field", "entity": "Student", "fields": [{{"name": "age", "type": "integer"}}]}}

User: "Delete field email from entity Teacher"
Response:
{{"action": "delete_field", "entity": "Teacher", "field": "email", "fields": []}}

User: "Rename entity Parent to Guardian"
Response:
{{"action": "rename_entity", "entity": "Parent", "new_entity_name": "Guardian", "fields": []}}

User: "Update app name from 'Admin App' to 'School Admin App'"
Response:
{{"action": "rename_app", "old_value": "Admin App", "new_app_name": "School Admin App"}}

User: "Add module Library"
Response:
{{"action": "add_module", "module": "Library", "items": []}}

User: "Delete module Academics"
Response:
{{"action": "delete_module", "module": "Academics"}}

User: "In module Library add item Punch-in-time with type datetime"
Response:
{{"action": "add_module_item", "module": "Library", "items": [{{"name": "Punch-in-time", "page": null, "type": "datetime"}}]}}

User: "Delete item Students from module Academics"
Response:
{{"action": "delete_module_item", "module": "Academics", "items": [{{"name": "Students"}}]}}

User: "Rename item Courses to Subjects in module Academics"
Response:
{{"action": "update_module_item", "module": "Academics", "items": [{{"name": "Courses", "new_value": "Subjects"}}]}}

User: "Add page Attendance of type BASE"
Response:
{{"action": "add_page", "page": "Attendance", "new_page_name": null, "new_description": null, "fields": [], "new_type": "BASE"}}

User: "Delete page User"
Response:
{{"action": "delete_page", "page": "User"}}

User: "Update description of page Message to 'All system messages'"
Response:
{{"action": "update_page", "page": "Message", "new_description": "All system messages"}}

# USER INPUT:
{prompt}
"""

    model = genai.GenerativeModel("gemini-1.5-flash")
    response = model.generate_content([system_prompt, prompt])
    raw_text = response.text.strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`")
        if raw_text.startswith("json"):
            raw_text = raw_text[len("json"):].strip()
    try:
        return json.loads(raw_text)
    except Exception:
        raise HTTPException(status_code=400, detail=f"Failed to parse AI response: {raw_text}")



# ---------------------------
# Main Endpoint
# ---------------------------
@app.post("/edit")
async def edit_value(req: EditRequest):
    db = client[f"org_{req.org_id}"]
    app_doc = await get_app(db, req.app_id)
    entity_ids = app_doc.get("entities", []) or []
    action = await ai_parse_prompt(req.prompt)

    if action["action"] == "add_field":
        entity_doc = await find_entity_by_name(db, entity_ids, action.get("entity"))
        return await add_field(db, req.app_id, entity_doc, action.get("fields", []))
    # if action["action"] == "update_field":
    #     entity_doc = await find_entity_by_name(db, entity_ids, action.get("entity"))
    #     return await update_field(db, entity_doc, action["field"], action["new_type"])
    if action["action"] == "update_field":
        entity_doc = await find_entity_by_name(db, entity_ids, action.get("entity"))
        updates = {}

        # Pass type if exists
        if action.get("new_type"):
            updates["type"] = action["new_type"]

        # Pass displayName rename if exists
        if action.get("new_display_name"):
            updates["new_display_name"] = action["new_display_name"]

        # Pass control/options/etc if exists
        if action.get("control"):
            updates["control"] = action["control"]
        if action.get("options"):
            updates["options"] = action["options"]
        if action.get("required") is not None:
            updates["required"] = action["required"]
        if action.get("visibility") is not None:
            updates["visibility"] = action["visibility"]

        return await update_field(db, entity_doc, action["field"], updates)




    if action["action"] == "delete_field":
        entity_doc = await find_entity_by_name(db, entity_ids, action.get("entity"))
        return await delete_field(db, entity_doc, action["field"])
    if action["action"] == "add_entity":
        return await add_entity(db, req.app_id, action["entity"],description=action.get("description", ""),module=action.get("module"))
    if action["action"] == "delete_entity":
        return await delete_entity(db, req.app_id, action["entity"])
    if action["action"] == "rename_entity":
        return await rename_entity(db, req.app_id, action["entity"], action["new_entity_name"])
    if action["action"] == "rename_app":
        return await rename_app(db, req.app_id, action["new_app_name"])
    if action["action"] == "update_app_metadata":
        return await update_app_metadata(db, req.app_id, action["metadata_field"], action["new_value"])
    # if action["action"] == "update_navigation":
    #     return await update_navigation(db, req.app_id, action["module"], action["items"])
    if action["action"] == "add_module":
        return await add_module(db, req.app_id, action["module"], action.get("items", []))
    if action["action"] == "update_module":
        return await update_module(db, req.app_id, action["module"], action.get("items", []))
    if action["action"] == "delete_module":
        return await delete_module(db, req.app_id, action["module"])
    
    if action["action"] == "add_module_item":
        return await add_module_item(db, req.app_id, action["module"], action["items"][0])

    if action["action"] == "delete_module_item":
        return await delete_module_item(db, req.app_id, action["module"], action["item_name"])

    if action["action"] == "update_module_item":
        return await update_module_item(db, req.app_id, action["module"], action["item_name"], action["new_item"])
    
    # if action["action"] == "add_page":
    #     return await add_page(db, req.app_id, action["page_name"], action.get("description", ""), action.get("type", "BASE"), action.get("parent_id"))
    
    if action["action"] == "add_page":
        # Step 1: find the entity
        entity_doc = await find_entity_by_name(db, entity_ids, action.get("entity"))
        parent_id = str(entity_doc["_id"]) if entity_doc else None

        # Step 2: create page with parentId = entityId
        return await add_page(
            db,req.app_id,action["page_name"],action.get("description", ""),action.get("type", "BASE"),parent_id,action.get("module")  
        )


    if action["action"] == "delete_page":
        return await delete_page(db, req.app_id, action["page"])

    if action["action"] == "update_page":
        return await update_page(db, action["page"], action.get("new_page_name"), action.get("new_description"), action.get("new_type"))


    return {"status": "error", "message": "Unsupported action"}



if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8021, reload=True)