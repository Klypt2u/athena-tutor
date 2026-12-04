"""AWS Lambda entry point for the free build.

The function serves the same FastAPI app as Render, including the chat page and the
REST API, through a Lambda Function URL. Mangum translates the HTTP event into an ASGI
call. Memory is written under ``/tmp`` because the deployment package is read-only;
set ``ATHENA_MEMORY_DIR=/tmp/athena-memory`` on the function.

Handler: ``lambda_handler.handler``
"""

from mangum import Mangum

from free_app import app

handler = Mangum(app, lifespan="off")
