
import os
import json
import boto3
from dotenv import load_dotenv

load_dotenv()

client = boto3.client(
    "bedrock-runtime",
    region_name=os.getenv("AWS_REGION"),
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
)

# Test 1: Amazon Titan Embeddings
embedding_response = client.invoke_model(
    modelId=os.getenv("BEDROCK_EMBEDDING_MODEL"),
    body=json.dumps({
        "inputText": "Hello Amazon Bedrock",
        "dimensions": 1024,
        "normalize": True
    }),
    contentType="application/json",
    accept="application/json"
)

embedding_data = json.loads(
    embedding_response["body"].read()
)

print("Embedding dimension:", len(embedding_data["embedding"]))

# Test 2: Amazon Nova Lite
chat_response = client.converse(
    modelId=os.getenv("BEDROCK_CHAT_MODEL"),
    messages=[
        {
            "role": "user",
            "content": [
                {"text": "Explain RAG in one sentence."}
            ]
        }
    ],
    inferenceConfig={"maxTokens": 200}
)

print(
    "Nova Response:",
    chat_response["output"]["message"]["content"][0]["text"]
)



# import os
# import json
# import boto3
# from dotenv import load_dotenv
# from botocore.exceptions import ClientError

# load_dotenv()

# region = os.getenv("AWS_REGION")
# embedding_model = os.getenv("BEDROCK_EMBEDDING_MODEL")

# print("Region:", region)
# print("Embedding Model:", embedding_model)

# # Check AWS credentials
# try:
#     sts = boto3.client(
#         "sts",
#         region_name=region,
#         aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
#         aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
#     )

#     identity = sts.get_caller_identity()
#     print("AWS Credentials: Valid")
#     print("AWS Account:", identity["Account"])

# except Exception as e:
#     print("Credential Error:", e)
#     raise SystemExit

# # Create Bedrock client
# client = boto3.client(
#     "bedrock-runtime",
#     region_name=region,
#     aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
#     aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
# )

# # Test Titan Embeddings
# try:
#     response = client.invoke_model(
#         modelId=embedding_model,
#         body=json.dumps({
#             "inputText": "Hello Amazon Bedrock",
#             "dimensions": 1024,
#             "normalize": True
#         }),
#         contentType="application/json",
#         accept="application/json"
#     )

#     data = json.loads(response["body"].read())

#     print("Titan Invocation: SUCCESS")
#     print("Embedding Dimension:", len(data["embedding"]))

# except ClientError as e:
#     print("Titan Invocation: FAILED")
#     print("AWS Error:", e.response["Error"]["Code"])
#     print("Error Message:", e.response["Error"]["Message"])