# One machine on AWS that runs the server's Docker image. Only one internet address can reach it.
# scripts/aws.py creates and removes all of it.

terraform {
  required_version = ">= 1.11"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.75"
    }
  }
}

variable "region" {
  type    = string
  default = "us-east-2" # The only one that my AWS account may use.
}

variable "my_address" {
  description = "The only internet address that can reach the server, such as 203.0.113.7"
  type        = string
  validation {
    condition     = can(cidrnetmask("${var.my_address}/32")) && var.my_address != "0.0.0.0"
    error_message = "This has to be one IPv4 address."
  }
}

variable "image" {
  description = "The start of the id of the Docker image, which is also its tag. So the machine never runs another one"
  type        = string
  validation {
    condition     = can(regex("^[0-9a-f]{12}$", var.image))
    error_message = "This has to be 12 digits or letters from a to f."
  }
}

variable "hours" {
  description = "The machine removes itself after this time, in case nobody else does"
  type        = number
  default     = 4
  validation {
    condition     = var.hours >= 1 && var.hours <= 12 && floor(var.hours) == var.hours
    error_message = "This has to be a whole number from 1 to 12."
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { project = "llm-server" } # scripts/aws.py finds everything that is left by this.
  }
}

# Holds the image, so the machine can fetch it.
resource "aws_ecr_repository" "server" {
  name         = "llm-server"
  force_delete = true # Together with the images in it.
}

resource "aws_security_group" "server" {
  name        = "llm-server"
  description = "Lets one address reach the server"
  ingress {
    from_port   = 8080
    to_port     = 8080
    protocol    = "tcp"
    cidr_blocks = ["${var.my_address}/32"]
  }
  egress { # For the image, Ubuntu's packages and AWS's management service.
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

# What the machine itself may do: fetch images, and take commands from its owner. That's why it needs no SSH.
resource "aws_iam_role" "server" {
  name = "llm-server"
  assume_role_policy = jsonencode({
    Version   = "2012-10-17"
    Statement = [{ Effect = "Allow", Action = "sts:AssumeRole", Principal = { Service = "ec2.amazonaws.com" } }]
  })
}

resource "aws_iam_role_policy_attachment" "server" {
  for_each   = toset(["AmazonSSMManagedInstanceCore", "AmazonEC2ContainerRegistryPullOnly"])
  role       = aws_iam_role.server.name
  policy_arn = "arn:aws:iam::aws:policy/${each.key}"
}

resource "aws_iam_instance_profile" "server" {
  name = "llm-server"
  role = aws_iam_role.server.name
}

# Ubuntu 24.04, like the image, so the server also runs there without Docker. That's how we measure what Docker costs.
data "aws_ssm_parameter" "ubuntu" {
  name = "/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id"
}

resource "aws_instance" "server" {
  ami                                  = data.aws_ssm_parameter.ubuntu.insecure_value
  instance_type                        = "c7i-flex.large" # In the free plan: 2 virtual processors with AVX-512, 4 GB.
  vpc_security_group_ids               = [aws_security_group.server.id]
  iam_instance_profile                 = aws_iam_instance_profile.server.name
  associate_public_ip_address          = true
  instance_initiated_shutdown_behavior = "terminate"
  user_data_replace_on_change          = true

  metadata_options {
    http_tokens                 = "required"
    http_put_response_hop_limit = 1 # The machine can get its credentials, but a container on it can't.
  }

  root_block_device {
    volume_type           = "gp3"
    volume_size           = 20
    encrypted             = true
    delete_on_termination = true
  }

  user_data = <<-EOT
    #!/bin/bash
    # First of all, before anything can fail. Unlike `shutdown` with a time, this also works after a restart.
    printf '[Service]\nExecStart=systemctl poweroff\n' > /etc/systemd/system/remove-itself.service
    printf '[Timer]\nOnCalendar=%s\nPersistent=true\n[Install]\nWantedBy=timers.target\n' "$(date -u -d '+${var.hours} hours' '+%F %T UTC')" > /etc/systemd/system/remove-itself.timer
    systemctl enable --now remove-itself.timer
    # Ubuntu updates itself after the first start. That would block the installation, and disturb the measurements later.
    systemctl disable --now apt-daily.timer apt-daily-upgrade.timer unattended-upgrades
    apt-get update
    apt-get -o DPkg::Lock::Timeout=300 install -y docker.io amazon-ecr-credential-helper python3-numpy
    mkdir -p /root/.docker
    echo '{"credHelpers": {"${split("/", aws_ecr_repository.server.repository_url)[0]}": "ecr-login"}}' > /root/.docker/config.json
    export HOME=/root
    # The image arrives some minutes after the machine was created.
    until docker pull ${aws_ecr_repository.server.repository_url}:${var.image}; do sleep 10; done
    docker run -d --name llm-server --restart unless-stopped -p 8080:8080 --read-only --cap-drop ALL --security-opt no-new-privileges \
      ${aws_ecr_repository.server.repository_url}:${var.image}
  EOT

  tags = { Name = "llm-server" }
}

output "machine" {
  value = aws_instance.server.id
}

output "address" {
  value = aws_instance.server.public_ip
}

output "repository" {
  value = aws_ecr_repository.server.repository_url
}
