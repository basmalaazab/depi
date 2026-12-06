# AWS and SageMaker deployment preparation

This package is prepared for a later deployment. **No AWS account, credentials, stack, endpoint, bucket, or ECR image was accessed or created while preparing it.** Creating the endpoint and API stacks below creates billable resources; run those commands only when you are ready and have selected an AWS account and Region.

## Windows prerequisites

- Install Python 3.11 and enable `python.exe` on PATH.
- Install Docker Desktop and start its Linux container engine; the Docker CLI alone is not enough.
- Install AWS CLI v2 and AWS SAM CLI using the official [AWS CLI Windows installer](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html) and [SAM CLI Windows installer](https://docs.aws.amazon.com/serverless-application-model/latest/developerguide/install-sam-cli.html).
- Configure an AWS profile only when you are ready to deploy. Required permissions include CloudFormation, IAM role passing, ECR, S3, SageMaker, Lambda, API Gateway, and DynamoDB actions. Use a same-Region S3 bucket and a SageMaker execution role that can pull the ECR image and read the model object.

Check local tools (these checks do not create resources):

```powershell
python --version
docker version
aws --version
sam --version
```

## Architecture and model boundary

- The default Student/Teacher demo and `/predict` policy keep the existing calibrated LinearSVC, its three decisions, and reviewed-model files unchanged.
- The separate `research_v0_3/` dataset and candidate artifacts are synthetic and pending human review; they are not loaded into the default model or dashboard evaluation.
- SageMaker hosts the unchanged current probability model. Lambda retains the vocabulary guard, confidence policy, hints, DynamoDB review queue, and learner-history logic. Set the optional `SageMakerEndpointName` SAM parameter to route probabilities through SageMaker; leave it blank to use Lambda's packaged model.
- SageMaker inference uses a custom Python 3.11 container with pinned dependencies, including scikit-learn 1.8.0 to match the serialized model. Never load joblib artifacts from untrusted sources.

The container listens on port 8080 and implements `GET /ping` and `POST /invocations`, as required by [SageMaker custom inference containers](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-inference-code.html). SageMaker extracts the model archive under `/opt/ml/model`.

## 1. Local validation (no AWS access)

From the project root, use the same Python interpreter for installation and pytest:

```powershell
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
sam validate --lint --template-file aws\template.yaml
sam validate --lint --template-file sagemaker\template.yaml
```

Package the existing model without retraining it:

```powershell
python sagemaker\package_model.py
Get-FileHash results\calibrated_model.joblib -Algorithm SHA256
```

Build the custom inference image locally:

```powershell
docker build --platform linux/amd64 -f sagemaker\serve\Dockerfile -t adaptive-tutor-sagemaker:current .
```

A successful local Docker build validates image construction only; it does not validate an AWS endpoint. For a container smoke test, mount the extracted model archive at `/opt/ml/model`, then call `GET /ping` and post JSON such as `{"answers":["a course-related answer"]}` to `/invocations`.

## 2. Deploy SageMaker endpoint (optional, billable)

Only perform this section after confirming account, Region, budget, and permissions. Choose an existing S3 bucket and ECR repository in the same Region. The execution role must trust `sagemaker.amazonaws.com`, pull the selected ECR image, and read the model archive.

```powershell
$Region = "us-east-1"
$AccountId = aws sts get-caller-identity --query Account --output text
$Bucket = "YOUR_EXISTING_BUCKET"
$Repo = "adaptive-tutor-sagemaker"
$ImageTag = "current"
$Endpoint = "adaptive-tutor-current"
$SageMakerRoleArn = "arn:aws:iam::${AccountId}:role/YOUR_SAGEMAKER_EXECUTION_ROLE"

aws ecr create-repository --repository-name $Repo --region $Region
$Registry = "${AccountId}.dkr.ecr.${Region}.amazonaws.com"
aws ecr get-login-password --region $Region | docker login --username AWS --password-stdin $Registry
docker tag "adaptive-tutor-sagemaker:current" "${Registry}/${Repo}:${ImageTag}"
docker push "${Registry}/${Repo}:${ImageTag}"
aws s3 cp sagemaker\build\model.tar.gz "s3://${Bucket}/adaptive-tutor/models/current/model.tar.gz" --region $Region

aws cloudformation deploy `
  --template-file sagemaker\template.yaml `
  --stack-name adaptive-tutor-sagemaker `
  --region $Region `
  --parameter-overrides `
    EndpointName=$Endpoint `
    ImageUri="${Registry}/${Repo}:${ImageTag}" `
    ModelDataUrl="s3://${Bucket}/adaptive-tutor/models/current/model.tar.gz" `
    SageMakerExecutionRoleArn=$SageMakerRoleArn
```

A real-time endpoint incurs charges while running. Delete the stack when finished:

```powershell
aws cloudformation delete-stack --stack-name adaptive-tutor-sagemaker --region $Region
```

The model object in S3 is not deleted automatically; handle it according to your retention policy.

## 3. Optionally connect Lambda to SageMaker

After the endpoint reaches `InService`, build and deploy the SAM API. Lambda's role has `sagemaker:InvokeEndpoint` scoped to the configured endpoint name. Leave the parameter blank to use Lambda's local model.

```powershell
sam validate --lint --template-file aws\template.yaml
sam build --use-container --template-file aws\template.yaml
sam deploy --guided --template-file aws\template.yaml --parameter-overrides SageMakerEndpointName=$Endpoint
```

API Gateway routes use AWS_IAM authorization. Scope student and teacher caller roles to the corresponding output ARNs; never put AWS credentials in browser or Streamlit code. The current demo identity uses a caller-supplied student ID; add an identity provider and bind learner IDs to authenticated claims before classroom use.

## Remaining production work

- No AWS or SageMaker resources have been deployed, and no live endpoint has been invoked.
- Confirm local SAM validation and Docker build in an environment with those tools and working package downloads.
- Production student identity, privacy review, teacher review of research data, cost review, VPC/network design, alarms, endpoint load testing, and live integration tests remain before classroom use.
- The current SageMaker model is the original 10-class calibrated classifier. The separate v0.3 five-class synthetic research pipeline is not a drop-in replacement.
