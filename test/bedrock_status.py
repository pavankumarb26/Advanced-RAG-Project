import boto3
import os
from dotenv import load_dotenv

load_dotenv()

client = boto3.client(
    "bedrock",
    region_name=os.getenv("AWS_REGION"),
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
)
models = [
    "amazon.titan-embed-text-v2:0",
    "amazon.nova-lite-v1:0"
]

for model in models:
    print("\nChecking:", model)

    try:
        result = client.get_foundation_model_availability(
            modelId=model
        )

        print("Authorization:", result["authorizationStatus"])
        print("Region:", result["regionAvailability"])
        print("Entitlement:", result["entitlementAvailability"])
        print("Agreement:", result["agreementAvailability"])

    except Exception as e:
        print("Error:", e)