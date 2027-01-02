# Checks what would be created, without an AWS account: terraform -chdir=infra/aws test

mock_provider "aws" {} # Stands in for AWS, so "creating" something here creates nothing.

variables {
  my_address = "203.0.113.7"
  image      = "0123456789ab"
}

run "only_my_address_reaches_one_port" {
  assert {
    condition = alltrue([for rule in aws_security_group.server.ingress :
    rule.from_port == 8080 && rule.to_port == 8080 && rule.protocol == "tcp" && rule.cidr_blocks == tolist(["203.0.113.7/32"]) && length(coalesce(rule.ipv6_cidr_blocks, [])) == 0])
    error_message = "something other than port 8080 from one address is open"
  }
  assert {
    condition     = length(aws_security_group.server.ingress) == 1
    error_message = "there should be exactly one way in"
  }
}

run "stays_cheap_and_removes_itself" {
  assert {
    condition     = aws_instance.server.instance_type == "c7i-flex.large"
    error_message = "this machine isn't in the free plan"
  }
  assert {
    condition     = aws_instance.server.instance_initiated_shutdown_behavior == "terminate" && strcontains(aws_instance.server.user_data, "date -u -d '+4 hours'")
    error_message = "the machine would keep running if nobody removed it"
  }
  assert {
    condition     = strcontains(aws_instance.server.user_data, "Persistent=true") && strcontains(aws_instance.server.user_data, "systemctl enable --now remove-itself.timer")
    error_message = "the machine would keep running after a restart"
  }
  assert {
    condition     = aws_instance.server.root_block_device[0].volume_size <= 20 && aws_instance.server.root_block_device[0].delete_on_termination
    error_message = "the disk is too large or would stay"
  }
  assert {
    condition     = aws_ecr_repository.server.force_delete
    error_message = "an image in the registry would stop everything from being removed"
  }
}

run "programs_on_the_machine_get_few_rights" {
  assert {
    condition     = aws_instance.server.metadata_options[0].http_tokens == "required" && aws_instance.server.metadata_options[0].http_put_response_hop_limit == 1
    error_message = "the container could get the machine's own credentials"
  }
  assert {
    condition     = toset([for attached in aws_iam_role_policy_attachment.server : attached.policy_arn]) == toset(["arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore", "arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryPullOnly"])
    error_message = "the machine has other rights than fetching the image and taking commands"
  }
  assert {
    condition     = alltrue([for option in ["--read-only", "--cap-drop ALL", "--security-opt no-new-privileges"] : strcontains(aws_instance.server.user_data, option)])
    error_message = "the container runs with more rights than in the checks"
  }
}

run "runs_exactly_this_image" {
  assert {
    condition     = strcontains(aws_instance.server.user_data, ":0123456789ab") && !strcontains(aws_instance.server.user_data, ":latest")
    error_message = "the machine could run an older image"
  }
  assert {
    condition     = aws_instance.server.user_data_replace_on_change
    error_message = "the machine would keep the old image when there's a new one"
  }
}

run "refuses_everyone" {
  command = plan
  variables {
    my_address = "0.0.0.0"
  }
  expect_failures = [var.my_address]
}

run "refuses_a_whole_network" {
  command = plan
  variables {
    my_address = "203.0.113.0/24"
  }
  expect_failures = [var.my_address]
}

run "refuses_to_run_for_days" {
  command = plan
  variables {
    hours = 48
  }
  expect_failures = [var.hours]
}
