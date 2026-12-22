# Order Support Agent — Version 2: Traditional AWS Serverless Deployment (Console)

**Goal:** Deploy the same LangGraph order support agent that we built locally in Version 1 on AWS using the AWS Console. We want to understand what changes when an agent moves from our computer to a serverless cloud environment.

The agent still answers order questions using tools, maintains conversation memory and manages its context through trimming and summarization. We change the hosting, persistent memory and credentials management — not the agent's purpose or its orchestration.

- **Version 1:** Local Python, LangGraph, FastAPI and in-process checkpointing.
- **Version 2:** Lambda, API Gateway, DynamoDB, Secrets Manager, IAM and CloudWatch. We continue using an external model provider.

**Region:** US East (Ohio) — `us-east-2`. Keep regional resources in this region throughout the practice. Names and ARN placeholders below must match your own AWS account.

**Model provider:** The original Version 2 source uses Gemini; in our hands-on deployment we switched to Groq. Both use the same AWS architecture. Keep the working provider, its API key and its model ID in your implementation. The instructions below use Groq for secret creation, and explain the equivalent Gemini configuration.

## Architecture

```text
Local HTTP client (AWS IAM credentials + SigV4)
                  |
           HTTPS request
                  v
       API Gateway (HTTP API)
           GET /health
           POST /chat
                  |
                  v
       AWS Lambda (Python 3.12)
           handler.py
                  |
                  v
          LangGraph agent
       context -> LLM -> tools
          ^                 |
          |_________________|
           |           |
           |           +--> External LLM API (Groq or Gemini)
           |
           +--> DynamoDB (conversation checkpoints)

Lambda reads the external model key from Secrets Manager.
IAM grants the required permissions.
Lambda logs and API Gateway access logs go to CloudWatch.
```

## Services used in this version

| **Service**                 | **Why we use it**                                                                     |
| --------------------------------- | ------------------------------------------------------------------------------------------- |
| AWS Lambda                        | Runs our Python agent when an API request arrives, without managing an application server.  |
| Amazon API Gateway                | Provides HTTPS endpoints and routes authenticated requests to Lambda.                       |
| Amazon DynamoDB                   | Stores LangGraph checkpoints so conversation state survives separate Lambda invocations.    |
| AWS Secrets Manager               | Stores the external model API key separately from the code.                                 |
| AWS IAM                           | Controls what Lambda can access, who can invoke the API and which services can call Lambda. |
| Amazon CloudWatch                 | Provides logs and metrics to inspect executions, latency and errors.                        |
| Groq / Gemini (external provider) | Runs the LLM used for reasoning, tool selection, summarization and final answers.           |

## 1. Application changes — from Version 1 to Version 2

Before opening the AWS Console, create a separate Version 2 project by copying the Version 1 code. We keep independent versions so it is easy to compare each implementation.

| **File / component** | **Version 1 — Local**                                   | **Version 2 — AWS Lambda**                                                                                                               |
| -------------------------- | -------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `agent.py`               | LangGraph nodes, edges and tool calling                        | Same graph; receives a checkpointer when built.                                                                                                 |
| `tools.py`               | Two read-only order tools using sample data                    | Unchanged.                                                                                                                                      |
| `context.py`             | History trimming and rolling summary                           | Unchanged.                                                                                                                                      |
| `model.py`               | Model key from local environment / `.env`                    | Retrieves key from Secrets Manager.                                                                                                             |
| `memory.py`              | In-process memory configured in the entry point                | New: creates the DynamoDB checkpointer.                                                                                                         |
| `api.py`                 | FastAPI routes and request validation                          | Replaced by `handler.py` for the Lambda request/response format.                                                                              |
| `main.py`                | Interactive terminal entry point                               | Not needed in the deployed backend; Lambda invokes the configured handler.                                                                      |
| `requirements.txt`       | Includes FastAPI, Uvicorn and local configuration dependencies | Removes dependencies needed only for local hosting; adds DynamoDB checkpoint integration and Boto3. Retain the chosen model provider's package. |
| `scripts/build_zip.sh`   | Not needed for local execution                                 | Packages Lambda-compatible source and dependencies.                                                                                             |
| `scripts/invoke_api.py`  | Not required for local FastAPI                                 | Signs API requests using the local AWS identity.                                                                                                |

### 1.1. Persistent conversation memory

In Version 1, `InMemorySaver` keeps checkpoint state inside the running Python process. If the process stops, memory is lost.

Lambda creates and reuses execution environments as needed. A subsequent request may run in a different environment, so we cannot rely on local Python memory for conversation state.

| **Approach**                             | **How it works**                                                                                                                          |
| ---------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| DynamoDB checkpointer **(our approach)** | LangGraph saves and loads checkpoints using the AWS-supported `DynamoDBSaver` integration. No continuously running database server is needed. |
| PostgreSQL checkpointer                        | Stores checkpoints in a PostgreSQL database; useful when a system already uses relational infrastructure.                                       |
| AgentCore Memory                               | A managed agent memory service with its own integration and memory model. We will practice it in a later version.                               |

We choose DynamoDB because it suits our small serverless application. We are not storing business order data in this table.

Add `langgraph-checkpoint-aws` and `boto3` to the backend dependencies. Create `backend/memory.py`:

```python
import os

from langgraph_checkpoint_aws import DynamoDBSaver


def create_checkpointer():
    return DynamoDBSaver(
        table_name=os.environ["DYNAMODB_TABLE"],
        region_name=os.environ["AWS_REGION"],
        ttl_seconds=7 * 24 * 60 * 60,
        enable_checkpoint_compression=True,
        consistent_read=True,
    )
```

- `DynamoDBSaver` implements LangGraph's checkpoint interface; we do not write custom DynamoDB save/load functions.
- `ttl_seconds` supplies a seven-day expiry timestamp for records to which the saver applies TTL. DynamoDB TTL must also be enabled on the table.
- Compression reduces stored checkpoint size. Consistent reads help see recently saved checkpoints, but do not coordinate concurrent graph updates.
- We pass this checkpointer to `build_agent(create_checkpointer())`. The graph itself still calls `builder.compile(checkpointer=checkpointer)`.

When a user sends a new message, the graph loads the relevant saved state, executes the required nodes and persists new checkpoints. A follow-up request with the same thread identity can continue the conversation. This is persistent **thread-level conversational memory**, not a new cross-thread, semantic long-term memory system.

Context management is still our code: `context.py` trims older history from the model context, summarizes excluded turns and preserves the recent messages. The summary is part of the graph state and is checkpointed too. DynamoDB does not summarize or trim history for us.

### 1.2. Connecting to the model and storing credentials

| **Approach**                    | **How it works**                                                                                                                                                        |
| ------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| External LLM **(our approach)** | Lambda calls our chosen provider's API over HTTPS. We retrieve its API key from Secrets Manager.                                                                              |
| Amazon Bedrock                        | Lambda can call supported Bedrock inference APIs using an IAM role with model invocation permissions, rather than an external provider key. We will practice this separately. |

Our `model.py` reads the secret using Boto3. In the Groq adaptation, the relevant code is:

```python
client = boto3.client("secretsmanager")
secret = client.get_secret_value(
    SecretId=os.environ["MODEL_SECRET_ARN"]
)
api_key = json.loads(secret["SecretString"])["GROQ_API_KEY"]
```

For Groq, import `ChatGroq` from `langchain_groq` and pass this key, the working `MODEL_NAME`, and the configured timeout/retry options to the model client. Keep `langchain-groq` in your requirements. For the original Gemini source, the key is `GOOGLE_API_KEY`, and the client and dependency are `ChatGoogleGenerativeAI` and `langchain-google-genai`. The exact JSON key must match what your Python code reads.

We could put the API key directly in Lambda environment variables, but using Secrets Manager lets us manage credentials independently of code and non-sensitive settings. We use environment variables for the secret ARN and model name, not the actual key. Boto3 obtains temporary AWS credentials from the Lambda execution role; we do not put AWS access keys in our source code.

The initialized graph and model client are cached in a warm Lambda environment. The secret is fetched when they are first initialized, not necessarily on every request. If the provider key changes, a warm instance may still have the old key; refresh the environment after changing it. A production application can implement an expiring secret cache.

### 1.3. Replacing FastAPI with a Lambda handler

Locally, Uvicorn runs an HTTP server, FastAPI matches the URL and HTTP method to a Python function, and the server returns the HTTP response.

With our AWS Lambda event-function deployment:

- API Gateway receives the HTTP request and converts it into a Lambda event.
- Lambda loads our handler and calls it with `event` and `context`.
- Our handler checks `event["routeKey"]`, validates the request and invokes the agent when appropriate.
- The handler returns the status code, headers and a JSON-encoded body. API Gateway converts that result into the HTTP response.

We do not need Uvicorn, a running server or the local terminal `main.py` in the deployed package.

**There are two common Lambda arrangements:**

| **Approach**                         | **How it works**                                                                                                                                |
| ------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| One shared Lambda **(our approach)** | Both `GET /health` and `POST /chat` point to one Lambda function. The handler dispatches the routes internally. Simple for a small related API.   |
| Multiple Lambda functions                  | Each endpoint or group of responsibilities has its own function and handler. Useful when permissions, scaling, deployment cycles or workloads differ. |

A Lambda function has one configured entry point, but that entry point can call any number of Python functions or handle multiple API routes. We could also retain a FastAPI application using an appropriate Lambda adapter (e.g. Mangum); for this version we implement the native Lambda handler to understand the event format.

**Is the name `handler.py` mandatory?** No. The configured entry point is `module_name.function_name`. We choose `handler.lambda_handler`, which means AWS imports `handler.py` (at the package root) and calls `lambda_handler(event, context)`. The names must match the configuration; neither name is mandatory.

The existing `backend/handler.py` performs these responsibilities:

1. Returns `{"status": "healthy"}` for `GET /health`, without calling the model or DynamoDB.
2. Accepts `POST /chat`, reading the verified IAM caller identity from API Gateway's request context.
3. Decodes the body when necessary and validates it with Pydantic (non-empty message, maximum 2,000 characters, optional UUID thread ID).
4. Creates a UUID for a new conversation, or uses the supplied thread ID for a follow-up. Internally, combines a hash of the authenticated principal with the UUID so different callers have distinct checkpoint namespaces.
5. Initializes the model and graph using `@lru_cache(maxsize=1)` and invokes the graph with a recursion limit of 12. The cache holds the initialized graph and clients, not authoritative conversation memory.
6. Returns the answer and thread ID, or an appropriate safe error response. Logs the Lambda request ID and error type without printing keys or chat messages.

The HTTP API contract remains:

| Method | Route       | Purpose                                              |
| ------ | ----------- | ---------------------------------------------------- |
| GET    | `/health` | Check that the handler is responding.                |
| POST   | `/chat`   | Run the agent and create or continue a conversation. |

### 1.4. Application packaging — build the deployment ZIP locally

Lambda's Python runtime provides the interpreter and certain libraries, including Boto3. It does not automatically install the third-party packages listed in our `requirements.txt`. We package the required dependencies (including our own Boto3 version to keep dependency versions consistent) and the Python code.

| **Approach**                      | **How it works**                                                                                                                  |
| --------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| ZIP deployment **(our approach)** | Source code and installed Python packages go into one deployment archive.                                                               |
| Lambda Layer                            | Shared dependencies are packaged separately in a layer and attached to compatible Lambda functions.                                     |
| Container image                         | Package the application and dependencies as a container and store it in ECR; useful for larger or more customized runtime environments. |

For this small application, a ZIP is enough. We do not need ECR, Docker at runtime or a layer.

**Project structure:**

```text
v02-lambda/
├── README.md
├── backend/
│   ├── agent.py
│   ├── context.py
│   ├── tools.py
│   ├── model.py
│   ├── memory.py
│   ├── handler.py
│   └── requirements.txt
├── scripts/
│   ├── build_zip.sh
│   └── invoke_api.py
├── build/package/       # generated during packaging
└── dist/
    └── lambda-deployment.zip
```

**Build from your own source, not a downloaded deployment file.** From the project root (the directory containing `backend/`):

```bash
python3.12 -m venv .venv
source .venv/bin/activate

# Optional: install dependencies for local development/tests.
python -m pip install -r backend/requirements.txt

# Build the actual Lambda-compatible package.
bash scripts/build_zip.sh
```

In the original source, the script performs the following steps. If building manually instead, run this from the project root:

```bash
mkdir -p build dist
rm -rf build/package
mkdir -p build/package

python -m pip install \
    --platform manylinux_2_34_x86_64 \
    --platform manylinux_2_28_x86_64 \
    --platform manylinux2014_x86_64 \
    --platform manylinux_2_17_x86_64 \
    --implementation cp \
    --python-version 3.12 \
    --only-binary=:all: \
    --no-compile \
    --target build/package \
    -r backend/requirements.txt

cp backend/*.py build/package/
rm -f dist/lambda-deployment.zip
(cd build/package && zip -r ../../dist/lambda-deployment.zip .)
```

Why these commands?

- We install into a separate deployment directory, rather than ZIP our virtual environment.
- Lambda runs on Linux. Some dependencies (e.g. Pydantic's native components) contain compiled binaries. On a Mac, a normal local pip install can produce incompatible macOS binaries. The platform, Python version and architecture flags request compatible Linux wheels for our Python 3.12 x86_64 Lambda.
- `--only-binary=:all:` prevents accidentally building native packages for the local OS; if no compatible wheels exist, build in a compatible Amazon Linux 2023 environment instead.
- We copy the Python modules, then ZIP the **contents** of the package directory, so the handler and imported modules are at the ZIP root.

Inspect the result:

```bash
unzip -l dist/lambda-deployment.zip | head -30
ls -lh dist/lambda-deployment.zip
```

The archive should contain `handler.py`, `agent.py`, `model.py`, `memory.py`, `context.py`, `tools.py` and installed dependencies such as `langgraph/`. Do not include `.env`, AWS credentials, the virtual environment or development/test dependencies.

Direct ZIP upload has a 50 MB compressed limit. Larger ZIPs within Lambda's 250 MB expanded package limit (including layers) can be deployed through S3. Our original packaged application was within both limits. The size of your Groq build may differ.

## 2. Implementation — AWS Console, step by step

We now have the application code and its deployment ZIP. We create the resources the application depends on first, then deploy and test the Lambda, and finally expose it through API Gateway.

### Step 1 — Create the DynamoDB checkpoint table

1. Open **DynamoDB → Tables → Create table**.
2. Configure:
   | **Setting** | **Value**                  |
   | ----------------- | -------------------------------- |
   | Table name        | `order-support-checkpoints-v2` |
   | Partition key     | `PK` (String)                  |
   | Sort key          | `SK` (String)                  |
   | Capacity mode     | On-demand                        |
   | Table class       | Standard                         |
   | Encryption        | Default AWS-owned key            |
3. Create the table and wait for its status to be **Active**.
4. Open the table's **Additional settings → Time to Live (TTL)**, enable TTL and set its attribute name to `ttl`.

**Why these settings?**

- `PK` and `SK` are the composite key schema expected by the installed DynamoDB checkpointer, not a schema for order records.
- On-demand capacity is simple for irregular usage; provisioned capacity is an alternative for workloads with predictable or separately managed throughput.
- The checkpointer writes expiration timestamps; DynamoDB's TTL feature deletes eligible items asynchronously. Seven days is our configured record expiry, not a promise that deletion occurs at exactly seven days.
- There is no need to manually insert records. LangGraph writes them while the agent executes.

### Step 2 — Store the LLM API key in Secrets Manager

1. In the external model provider's console, obtain a working API key.
2. Open **Secrets Manager → Store a new secret → Other type of secret**.
3. Add the JSON key-value pair: key `GROQ_API_KEY`, value your actual Groq API key. For the original Gemini implementation use `GOOGLE_API_KEY` instead.
4. Keep the default `aws/secretsmanager` encryption key and click **Next**.
5. Enter a secret name, e.g. `order-support-v2/groq` (or `order-support-v2/gemini`). Keep automatic rotation disabled for this practice; rotation of external credentials requires a compatible mechanism.
6. Review and store the secret. Open it and copy the **full Secret ARN**, including its generated suffix.

The secret's name is not special. The ARN identifies the secret; the JSON field name identifies the API key inside its value. Both must match what the application expects.

### Step 3 — Create the Lambda execution role in IAM

Our Lambda needs permission to read the secret, read/write checkpoints and send logs.

1. Open **IAM → Roles → Create role**.
2. Select **AWS service**, then **Lambda** as the service/use case.
3. Attach the AWS-managed policy `AWSLambdaBasicExecutionRole`. This allows Lambda to create log groups, create log streams and publish log events.
4. Set role name to `order-support-lambda-role-v2`. Create the role.
5. Open that role → **Add permissions → Create inline policy → JSON**.
6. Paste the following policy. Replace `YOUR_ACCOUNT_ID` and `YOUR_FULL_SECRET_ARN` with the real values:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "LangGraphCheckpointAccess",
      "Effect": "Allow",
      "Action": [
        "dynamodb:GetItem",
        "dynamodb:PutItem",
        "dynamodb:Query",
        "dynamodb:BatchGetItem",
        "dynamodb:BatchWriteItem"
      ],
      "Resource": "arn:aws:dynamodb:us-east-2:YOUR_ACCOUNT_ID:table/order-support-checkpoints-v2"
    },
    {
      "Sid": "ReadModelCredential",
      "Effect": "Allow",
      "Action": "secretsmanager:GetSecretValue",
      "Resource": "YOUR_FULL_SECRET_ARN"
    }
  ]
}
```

7. Review and save the inline policy as `order-support-agent-access`.

**What does IAM configure automatically?** Choosing the Lambda use case creates a trust relationship that permits the Lambda service (`lambda.amazonaws.com`) to assume this role. At runtime, AWS supplies temporary role credentials to Lambda. We explicitly attach permission policies to define which resources those credentials can access.

The managed logging policy covers the standard log permissions; the inline policy restricts application access to our own table and secret. We do not grant full DynamoDB or Secrets Manager access. A customer-managed KMS encryption key may require additional scoped permissions.

### Step 4 — Create and configure Lambda

1. Open **Lambda → Event Functions (or Functions) → Create function → Author from scratch**.
2. Configure:

   | **Setting** | **Value**                                       |
   | ----------------- | ----------------------------------------------------- |
   | Function name     | `order-support-agent-v2`                            |
   | Runtime           | Python 3.12                                           |
   | Architecture      | x86_64                                                |
   | Execution role    | Use existing role → `order-support-lambda-role-v2` |
3. Keep Function URL and VPC attachment disabled. Click **Create function**.
4. Open **Code → Upload from → .zip file**. Select your locally built `dist/lambda-deployment.zip` and save.
5. In **Runtime settings → Edit**, set the handler to `handler.lambda_handler`. Save. It must match your file and Python function.
6. In **Configuration → General configuration → Edit**, set:

   | **Setting** | **Value** |
   | ----------------- | --------------- |
   | Memory            | 1,024 MB        |
   | Ephemeral storage | 512 MB          |
   | Timeout           | 29 seconds      |

   We increase memory and timeout because the graph may need multiple model calls. These are initial practice settings, not universal production defaults. An HTTP API has a 30-second maximum integration timeout, so increasing Lambda's timeout alone cannot extend the synchronous HTTP deadline.
7. In **Configuration → Environment variables → Edit**, add:

   | **Key**            | **Value**                                                        |
   | ------------------------ | ---------------------------------------------------------------------- |
   | `DYNAMODB_TABLE`       | `order-support-checkpoints-v2`                                       |
   | `MODEL_SECRET_ARN`     | Full ARN copied from Secrets Manager                                   |
   | `MODEL_NAME`           | Your working Groq model ID (or Gemini model ID in the original source) |
   | `HISTORY_TOKEN_BUDGET` | `800`                                                                |

   Save. `AWS_REGION` is automatically provided by Lambda; do not add it manually. The history budget is approximate and is not a limit on the whole model request.

**Why no VPC or Function URL?** Lambda's default networking can reach the AWS service endpoints and the public external model API. Connecting it to our own VPC would introduce extra networking configuration if it needs internet access. We use API Gateway as the HTTP entry point instead of adding a separate Function URL.

### Step 5 — Test Lambda directly before creating API Gateway

Open **Lambda → Test → Create new test event**. Use private test events.

**Test A — Health**

```json
{
  "version": "2.0",
  "routeKey": "GET /health"
}
```

Expected response: `statusCode: 200` and a JSON-encoded body containing `{"status":"healthy"}`. This confirms the handler responds; it does not test model access or DynamoDB.

**Test B — Start a conversation**

```json
{
  "version": "2.0",
  "routeKey": "POST /chat",
  "requestContext": {
    "authorizer": {
      "iam": {
        "userArn": "arn:aws:iam::111122223333:user/console-test"
      }
    }
  },
  "isBase64Encoded": false,
  "body": "{\"message\":\"What is the status of order 1001?\"}"
}
```

Expected: `statusCode: 200`; the response body contains a UUID `thread_id` and a message saying order 1001 has shipped. Save the UUID.

This is a synthetic API Gateway event for an authorized operator testing Lambda directly. The identity is a test value; it does not authenticate a real user. For the real API, API Gateway verifies IAM authentication before providing caller context. Do not permit arbitrary clients to invoke Lambda directly.

**Test C — Follow-up using persistent memory**

Reuse the same test event and change only the body:

```json
{
  "version": "2.0",
  "routeKey": "POST /chat",
  "requestContext": {
    "authorizer": {
      "iam": {
        "userArn": "arn:aws:iam::111122223333:user/console-test"
      }
    }
  },
  "isBase64Encoded": false,
  "body": "{\"message\":\"What did I purchase in that order?\",\"thread_id\":\"REPLACE_WITH_RETURNED_UUID\"}"
}
```

Expected: the agent understands which order we mean and answers that it contains a laptop. Use the same synthetic principal and thread UUID.

A green Lambda test result means the invocation returned without an unhandled exception. Our handler can return `statusCode: 500` even when the invocation itself is marked successful. Always inspect the returned body and status code.

**Verify the DynamoDB memory:** Open **DynamoDB → Tables → order-support-checkpoints-v2 → Explore table items**. After a successful chat, there should be checkpoint records with `PK`, `SK`, checkpoint data and expiry attributes where applicable. Several items for one conversation are normal because LangGraph saves state at execution steps. Some stored data is serialized or compressed; it need not look like a plain chat transcript. Run another request with the same thread and check that state is updated. The unchanged application logic can recover state from DynamoDB even when a new execution environment is used.

**Verify CloudWatch logs:** Open Lambda's **Monitor → View CloudWatch logs**, or open **CloudWatch → Log groups → /aws/lambda/order-support-agent-v2**.

- Lambda captures runtime messages, `print()` output and Python logging messages automatically, provided the execution role has the necessary permissions. We already attached `AWSLambdaBasicExecutionRole` in Step 3; we do not need to call CloudWatch in our Python code.
- `START` / `END`: invocation boundaries.
- `REPORT`: duration and memory information.
- `Chat completed`: our application's successful chat log with request ID.
- `WARNING` / `ERROR`: messages from our application or runtime. The handler intentionally avoids exposing raw provider errors and sensitive input.

The default Lambda log group normally appears after the first invocation that emits logs. Logs can take time to appear. Set retention to seven days for this practice (instead of retaining indefinitely), if appropriate.

### Step 6 — Create API Gateway and connect it to Lambda

Lambda is working directly, but we need HTTPS endpoints for clients.

| **API Gateway type**        | **When it is useful**                                                                                    |
| --------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| HTTP API **(our approach)** | Lightweight HTTP routing, Lambda proxy integration and IAM/JWT authorization for a small request/response API. |
| REST API                          | More advanced API management features, validation or integration requirements.                                 |
| WebSocket API                     | Persistent bidirectional connections for real-time communication.                                              |

1. Open **API Gateway → Create API → HTTP API → Build**.
2. API name: `order-support-api-v2`.
3. Add a **Lambda integration**, selecting `order-support-agent-v2`.
4. Configure two routes, both pointing to the same integration:
   | **Method** | **Path** |
   | ---------------- | -------------- |
   | GET              | `/health`    |
   | POST             | `/chat`      |
5. Keep the stage named `$default` with **Auto-deploy enabled**. Review and create.
6. Open **Develop → Routes**, confirm both routes point to Lambda, and remove any unintended catch-all `$default` route. The `$default` *stage* should remain.
7. Open **Develop → Integrations**, verify the payload format version is **2.0** (the event format our handler reads).
8. Open **Deploy → Stages → $default** and copy the invoke URL.

```text
https://YOUR_API_ID.execute-api.us-east-2.amazonaws.com
```

The two endpoints are this URL plus `/health` or `/chat`. Auto-deploy applies route/configuration changes automatically; a default stage does not require a stage name in the URL.

**What happens automatically?** The console normally adds a Lambda resource-based permission allowing API Gateway to invoke the selected function. Verify it in **Lambda → Configuration → Permissions → Resource-based policy statements**. This permission is separate from the execution role we created for Lambda itself.

#### Configure API authorization

| **Authorization**          | **How it works**                                                                                                           |
| -------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| AWS IAM **(our approach)** | AWS clients sign their requests using AWS credentials and must have permission to invoke the route.                              |
| JWT authorizer                   | Validates identity-provider tokens; a common option for customer-facing applications using Cognito or another identity provider. |
| Lambda authorizer                | Custom authorization logic in a separate Lambda.                                                                                 |
| None                             | Allows unauthenticated calls, which is not appropriate for this model-backed chat API.                                           |

Open **Develop → Authorization** and attach **AWS_IAM** to both routes. Confirm each route shows IAM authorization.

There are **three distinct permission relationships**:

| **Who calls whom**                        | **Permission**                                                                                              |
| ----------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| Client → API Gateway                           | Client identity policy grants `execute-api:Invoke`.                                                             |
| API Gateway → Lambda                           | Lambda resource-based policy grants `lambda:InvokeFunction` to the API Gateway service for the appropriate API. |
| Lambda → DynamoDB, Secrets Manager, CloudWatch | Lambda execution role grants the required AWS service actions.                                                    |

IAM authorization does not require us to create a separate Lambda authorizer. The API Gateway service authenticates the signed request before forwarding it. Our handler then uses its verified caller identity for checkpoint separation.

We use a local Python client for testing, not a browser frontend. Therefore we do not configure CORS in this lab. CORS is not authentication.

#### Configure API Gateway access logging

Lambda logging and API Gateway logging are different. Lambda logs show what happened in the function. API access logs show HTTP requests, routes, status codes and latency, including requests rejected before Lambda executes.

1. Open **CloudWatch → Logs → Log groups → Create log group**.
2. Name: `/aws/apigateway/order-support-api-v2`. Set retention to seven days if appropriate, and copy the log group ARN.
3. Return to **API Gateway → order-support-api-v2 → Monitor → Logging**.
4. Select stage `$default`, choose **Edit**, enable access logging, enter the log group ARN and use a JSON format such as:

```json
{"requestId":"$context.requestId","routeKey":"$context.routeKey","status":"$context.status","responseLatency":"$context.responseLatency","integrationError":"$context.integrationErrorMessage"}
```

5. Save. The deployment identity must have the permissions needed to configure log delivery. This is not a permission we add to the Lambda execution role.

We may also configure modest stage throttling for practice under the API's throttling settings. Throttling helps limit excess requests, but isn't a strict cost cap. No custom gateway authorizer, WAF or other security service is needed for this learning version.

### Step 7 — Test the complete application from your computer

A normal unsigned HTTP call (including a basic Postman or curl request) cannot invoke our IAM-authorized API. Clients must sign requests with AWS Signature Version 4 (SigV4). The AWS SDK handles the signing.

**Configure local AWS credentials:** Use an existing authorized AWS CLI profile, preferably temporary credentials (e.g. IAM Identity Center using `aws sso login --profile YOUR_PROFILE`, if configured). If using a supported AWS CLI browser-login profile, use `aws login --profile YOUR_PROFILE`. Never copy AWS access keys into the Python file.

```bash
export AWS_PROFILE=YOUR_PROFILE
aws sts get-caller-identity
python -m pip install "boto3[crt]"
```

The CLI command confirms which account and principal your client is using. The Boto3 CRT extra supports the AWS CLI login credential provider, when used.

If your client principal does not already have API invocation permissions, grant it the following scoped policy through your IAM administrator. Replace the account and API IDs. This policy belongs to the **caller**, not the Lambda execution role.

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": "execute-api:Invoke",
      "Resource": [
        "arn:aws:execute-api:us-east-2:YOUR_ACCOUNT_ID:YOUR_API_ID/$default/GET/health",
        "arn:aws:execute-api:us-east-2:YOUR_ACCOUNT_ID:YOUR_API_ID/$default/POST/chat"
      ]
    }
  ]
}
```

**Use the included signed client (`scripts/invoke_api.py`) from the project root:**

```bash
python scripts/invoke_api.py \
  --url https://YOUR_API_ID.execute-api.us-east-2.amazonaws.com/chat \
  --region us-east-2 \
  --message "What is the status of order 1001?"
```

Expected response: a thread ID and a response indicating the order is shipped.

```bash
python scripts/invoke_api.py \
  --url https://YOUR_API_ID.execute-api.us-east-2.amazonaws.com/chat \
  --region us-east-2 \
  --thread-id YOUR_RETURNED_UUID \
  --message "What did I purchase in that order?"
```

Expected: the agent answers laptop. The real API thread is separate from the direct Lambda console-test thread (different caller identity). Always reuse the same real principal and its returned thread ID.

For checking both routes in one local test, the same signing mechanism can be used in a short `scripts/test_api.py`:

```python
import json
import urllib.request

import boto3
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest

BASE_URL = "https://YOUR_API_ID.execute-api.us-east-2.amazonaws.com"
REGION = "us-east-2"


def call(method, path, payload=None):
    credentials = boto3.Session().get_credentials()
    if credentials is None:
        raise RuntimeError("Configure your local AWS profile first.")

    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = AWSRequest(
        method=method,
        url=BASE_URL + path,
        data=body,
        headers={"Content-Type": "application/json"},
    )
    SigV4Auth(
        credentials.get_frozen_credentials(), "execute-api", REGION
    ).add_auth(request)

    http_request = urllib.request.Request(
        request.url, data=body, headers=dict(request.headers), method=method
    )
    with urllib.request.urlopen(http_request, timeout=35) as result:
        data = json.load(result)
        print(result.status, data)
        return data


call("GET", "/health")
first = call("POST", "/chat", {"message": "What is the status of order 1001?"})
call("POST", "/chat", {
    "message": "What did I purchase in that order?",
    "thread_id": first["thread_id"],
})
```

Set the actual base URL, then run `python scripts/test_api.py`. The standard library handles HTTP, while Boto3/Botocore obtain credentials and sign the requests. The two tests are alternatives: use the included command-line client for individual chat requests or the small test script for both endpoints.

**End-to-end test cases:** Model responses are nondeterministic, so check meaning rather than exact sentence wording.

| **Test**                    | **Expected result**                                                              |
| --------------------------------- | -------------------------------------------------------------------------------------- |
| Signed `GET /health`            | HTTP 200; healthy.                                                                     |
| New chat: order 1001 status       | HTTP 200; shipped; new UUID.                                                           |
| Same thread: what did I purchase? | HTTP 200; laptop.                                                                      |
| New thread without an order ID    | Agent requests the missing order ID rather than reusing the previous thread's history. |
| Nonexistent order                 | Agent reports that order was not found rather than inventing details.                  |
| Empty message / invalid UUID      | HTTP 422; rejected by request validation.                                              |
| Unsigned request                  | Rejected by API Gateway; no authorized chat execution.                                 |
| DynamoDB table items              | Checkpoints from successful chat invocations.                                          |
| CloudWatch                        | Lambda execution logs and API access logs visible in their respective groups.          |

To test unsigned access deliberately, use `curl -i https://YOUR_API_ID.execute-api.us-east-2.amazonaws.com/health`. With IAM enabled this should be rejected, typically with HTTP 403.

## 3. What AWS handles vs. what we implement

| **Responsibility**                                   | **Who handles it?**                                                                               |
| ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| Starting, reusing and scaling execution environments       | Lambda                                                                                                  |
| Receiving HTTP requests and routing to Lambda              | API Gateway, after we configure routes/integration                                                      |
| Checking SigV4 and IAM access                              | API Gateway + IAM, after authorization is enabled                                                       |
| Supplying temporary AWS credentials and runtime region     | Lambda + IAM                                                                                            |
| Durable checkpoint storage and TTL deletion                | DynamoDB; we configure the table and expiry attribute                                                   |
| Reading/writing LangGraph checkpoints                      | DynamoDBSaver integration used by our graph                                                             |
| Protecting the stored model credential                     | Secrets Manager; our code retrieves it                                                                  |
| Sending Lambda runtime/application logs                    | Lambda + CloudWatch, with logging permissions                                                           |
| Recording API access logs                                  | API Gateway + CloudWatch, after explicit logging configuration                                          |
| Request validation and routing inside Lambda               | Our `handler.py`                                                                                      |
| Model calls, tool selection, tool execution and graph loop | Our model integration and LangGraph application                                                         |
| Conversation identity, trimming and summarization          | Our application code                                                                                    |
| Evaluations, AI guardrails and agent-level tracing         | Not automatically provided by this hosting setup; we will extend them in later practice where relevant. |

This version still uses LangGraph as the agent orchestration framework. Traditional AWS services provide the infrastructure around it, not a managed agent orchestration layer.

## 4. Troubleshooting

### Issues encountered during our implementation

| **Issue**                                | **What we learned / fixed**                                                                                                                                                |
| ---------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| pip could not find `requirements.txt`        | The file is inside `backend/`, not the project root. From the root, use `pip install -r backend/requirements.txt`.                                                           |
| External model credential configuration failed | We corrected the Groq JSON field name to `GROQ_API_KEY` (the incomplete `GRO` key did not match the code). The secret ARN, JSON key and provider integration must all agree. |

### Common issues to check

| **Result**                                  | **What to check**                                                                                                                                                                         |
| ------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Unable to import module / native dependency error | ZIP root, runtime Python version, Linux wheels, CPU architecture, and that all dependencies were installed.                                                                                     |
| Handler not found                                 | Runtime settings must point to `handler.lambda_handler`, or your actual module/function names.                                                                                                |
| Secret retrieval error                            | Exact ARN, region, Lambda role's `GetSecretValue` permission, exact JSON field name, key validity and cached model initialization.                                                            |
| DynamoDB AccessDenied or resource not found       | Execution role's table policy, actual table name, region, active table status and required key schema.                                                                                          |
| DynamoDB table has no items                       | Run a successful POST chat, not just GET health; check the correct region/table and inspect Lambda logs.                                                                                        |
| Model error                                       | Correct provider package, accessible model ID, valid API key, provider quota and network access.                                                                                                |
| Lambda returns 500                                | Inspect CloudWatch request logs; our handler masks internal exception details and logs the exception type. Never print credentials to debug it.                                                 |
| Lambda times out / API returns 504                | Inspect model-call count and latency. Tool loops and summarization can require several model calls. Our timeout and graph limits reduce risk but do not guarantee completion within 30 seconds. |
| API returns 403                                   | Check IAM authorization, signed request, local profile, region, credentials and route permissions.                                                                                              |
| API integration returns 5xx                       | Verify the integration, payload version 2.0, Lambda invoke permission, function response format and access logs.                                                                                |
| Agent forgets earlier messages                    | Confirm the same authenticated principal and UUID are reused, the table contains checkpoints and records haven't expired.                                                                       |
| No CloudWatch logs visible                        | Check log group region, role logging permissions, invocation history, access logging settings and possible delivery delay.                                                                      |

## 5. Scope, costs and cleanup

This is a small realistic deployment pattern, not a finished customer-facing product. The order tools intentionally use sample records; no order system authorization or write operations are implemented. The IAM caller-scoped thread design is suitable for our internal practice (assumed-role session identities may change; a customer-facing app should use stable authenticated application user IDs). Submit one request at a time per thread; consistent DynamoDB reads do not prevent overlapping writes. Context summarization can lose information, and older checkpoints may outlive the active model context until TTL cleanup. We will address advanced concurrency, long-running work, stronger guardrails and agent-level observability when learning those features.

AWS services and the external model may incur charges. Check billing and configure a budget alert if needed; a budget alert is not a hard spending limit.

**Delete the working console deployment.** If you finish the practice and no longer need it:

1. Delete the API Gateway HTTP API.
2. Delete the Lambda function.
3. Delete the DynamoDB table only after confirming you no longer need conversation checkpoints.
4. Schedule the dedicated practice secret for deletion only if it is no longer used.
5. Delete the dedicated Lambda role and its inline policy if nothing else depends on it.
6. Remove the Lambda and API Gateway log groups and any temporary S3 deployment artifacts you created. Deleting Lambda does not necessarily delete its logs.
7. Review remaining resources and AWS billing.

## 6. Next — Automated deployment

We have kept the console implementation separate from infrastructure automation. Next we will use **AWS SAM** to reproduce this architecture from code, compare what SAM and CloudFormation create for us, and deploy/test it. We will document that implementation separately.

SAM is not included here yet. We will decide how to handle existing resources before creating a stack so we do not unintentionally deploy duplicate named resources or delete existing conversation memory.

## Official AWS references

- [LangGraph checkpoint persistence with DynamoDB](https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/ddb-langgraph-checkpoint.html)
- [Python Lambda deployment ZIPs](https://docs.aws.amazon.com/lambda/latest/dg/python-package.html)
- [Lambda deployment quotas](https://docs.aws.amazon.com/lambda/latest/dg/gettingstarted-limits.html)
- [Lambda Python handler](https://docs.aws.amazon.com/lambda/latest/dg/python-handler.html)
- [Lambda environment variables](https://docs.aws.amazon.com/lambda/latest/dg/configuration-envvars.html)
- [Secrets Manager and Python SDK](https://docs.aws.amazon.com/secretsmanager/latest/userguide/retrieving-secrets-python-sdk.html)
- [Lambda CloudWatch logging](https://docs.aws.amazon.com/lambda/latest/dg/monitoring-cloudwatchlogs.html)
- [HTTP API Lambda proxy integration](https://docs.aws.amazon.com/apigateway/latest/developerguide/http-api-develop-integrations-lambda.html)
- [HTTP API IAM authorization](https://docs.aws.amazon.com/apigateway/latest/developerguide/http-api-access-control-iam.html)
- [HTTP API access logging](https://docs.aws.amazon.com/apigateway/latest/developerguide/http-api-logging.html)
- [HTTP API quotas](https://docs.aws.amazon.com/apigateway/latest/developerguide/http-api-quotas.html)

**Documentation note:** This README describes our manual learning implementation and expected verification results. The original supplied Gemini source/deployment archives have not been modified. Your own Groq model ID and secret ARN belong to your account and are not reproduced here. The source was previously tested offline; live AWS execution is performed in your own account, not by this README.
