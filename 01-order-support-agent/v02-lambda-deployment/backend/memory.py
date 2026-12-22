import os

from langgraph_checkpoint_aws import DynamoDBSaver

def create_checkpointer():
    return DynamoDBSaver(
        table_name=os.environ["DYNAMODB_TABLE"],
        region_name=os.environ["REGION_NAME"],
        ttl_seconds=7 * 24 * 60 * 60,
        enable_checkpoint_compression=True,
        consistent_read=True
    )
