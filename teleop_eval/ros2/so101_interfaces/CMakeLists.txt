cmake_minimum_required(VERSION 3.25)
project(so101_interfaces)

find_package(ament_cmake REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(
  ${PROJECT_NAME}
  action/MoveToTheStartPose.action
  msg/ArmReport.msg
  msg/BlockJudgment.msg
  msg/DecisionOfThePolicy.msg
  msg/JointTargets.msg
  msg/PolicyInUse.msg
  msg/StateOfTheSimulation.msg
  msg/SupervisorState.msg
  msg/TaskProgress.msg
  srv/BreakSomething.srv
  srv/PlaceTheBlock.srv
  DEPENDENCIES
  builtin_interfaces
  geometry_msgs
  std_msgs)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
