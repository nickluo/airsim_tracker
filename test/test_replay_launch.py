"""replay_launch.py: the tracker runs with the operating point of launch.py, parameters keep
their type, and the launch talks only to itself."""
import ast
import importlib.util
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).parents[1]
LAUNCH = ROOT / 'launch'


def parse(path):
    return ast.parse(path.read_text())


def function(tree, name):
    return next(node for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef) and node.name == name)


def called(expression, name):
    """Is this a call of `name` (plain function or method)?"""
    return isinstance(expression, ast.Call) and getattr(
        expression.func, 'attr', getattr(expression.func, 'id', '')) == name


def canonical(expression, arguments, assignments):
    """Text of a default value: constants as text, launch arguments through their defaults,
    model files by their base name (the share directory differs between the two files)."""
    if expression is None:
        return None
    if isinstance(expression, ast.Constant):
        return expression.value if isinstance(expression.value, str) else repr(expression.value)
    if called(expression, '_setting'):                    # _setting('name', type): the argument
        return canonical(arguments[expression.args[0].value], arguments, assignments)
    if called(expression, 'LaunchConfiguration'):
        return canonical(arguments[expression.args[0].value], arguments, assignments)
    if called(expression, 'join'):
        return canonical(expression.args[-1], arguments, assignments)
    if isinstance(expression, ast.Name):                   # a variable of the launch file
        return canonical(assignments[expression.id], arguments, assignments)
    raise AssertionError(f'unexpected default: {ast.dump(expression)}')


def simulator_values():
    """Tracker parameters launch.py gives its node, as text."""
    tree, arguments, assignments = parse(LAUNCH / 'launch.py'), {}, {}
    for call in ast.walk(tree):
        if called(call, 'DeclareLaunchArgument'):
            arguments[call.args[0].value] = next(
                (keyword.value for keyword in call.keywords if keyword.arg == 'default_value'), None)
    for node in ast.walk(function(tree, 'generate_launch_description')):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assignments[target.id] = node.value
    nodes = [call for call in ast.walk(tree) if called(call, 'Node')]
    assert len(nodes) == 1
    parameters = next(keyword.value for keyword in nodes[0].keywords if keyword.arg == 'parameters')
    dictionary = next(item for item in parameters.elts if isinstance(item, ast.Dict))
    return {key.value: canonical(value, arguments, assignments)
            for key, value in zip(dictionary.keys, dictionary.values)}


def replay_values():
    """Tracker parameters replay_launch.py gives its node, as text."""
    tree = parse(LAUNCH / 'replay_launch.py')
    arguments = {}
    listing = next(node for node in tree.body if isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id == 'ARGUMENTS' for target in node.targets))
    for item in listing.value.elts:
        name, default = item.elts[0], item.elts[1]
        arguments[name.value] = None if isinstance(default, ast.Constant) and default.value in (None, '') \
            and name.value == 'video' else default
    result = function(tree, 'tracker_parameters').body[-1].value
    return {key.value: canonical(value, arguments, {}) for key, value in zip(result.keys, result.values)}


#: what the replay deliberately does differently from the simulator launch
SIMULATOR_ONLY = {'camera.width_px', 'camera.height_px', 'capture_rate', 'enable_gimbal'}
DIFFERENT = {'camera.fov_deg', 'show_video', 'profile'}
#: set by the replay launch only, at the node's own declared default
REPLAY_ONLY = {'max_position_jump', 'position_jump_size_ratio'}


def test_the_replay_runs_the_tracker_with_the_operating_point_of_launch_py():
    simulator, replay = simulator_values(), replay_values()
    for name in set(simulator) & set(replay) - DIFFERENT:
        assert replay[name] == simulator[name], name
    assert set(simulator) - set(replay) == SIMULATOR_ONLY
    assert set(replay) - set(simulator) == REPLAY_ONLY


def node_defaults():
    declared = {}
    for call in ast.walk(parse(ROOT / 'airsim_tracker' / 'airsim_tracker_node.py')):
        if called(call, 'declare_parameter'):
            declared[call.args[0].value] = call.args[1]
    return declared


def test_the_extra_knobs_are_left_at_the_node_defaults():
    """launch.py does not set them; the replay exposes them for other resolutions and other
    trackers' settings, and must default them to what the node declares."""
    replay, declared = replay_values(), node_defaults()
    for name in REPLAY_ONLY:
        assert replay[name] == repr(declared[name].value), name


def declared_types():
    """parameter -> Python type the node declares it with."""
    declared = {}
    for call in ast.walk(parse(ROOT / 'airsim_tracker' / 'airsim_tracker_node.py')):
        if called(call, 'declare_parameter') and len(call.args) >= 2 and isinstance(call.args[1], ast.Constant):
            declared[call.args[0].value] = type(call.args[1].value)
    for call in ast.walk(parse(ROOT / 'airsim_tracker' / 'replay_tracker_node.py')):
        if called(call, 'declare_parameter') and len(call.args) >= 2 and isinstance(call.args[1], ast.Constant):
            declared[call.args[0].value] = type(call.args[1].value)
    assert declared['target_class_id'] is int and declared['enable_dcf'] is bool
    return declared


def test_constants_have_the_type_the_node_declares():
    """A constant in a launch parameter dict is passed as it is: the node refused to start on
    target_class_id='0' (a string where an integer is declared)."""
    tree = parse(LAUNCH / 'replay_launch.py')
    declared = declared_types()
    for name in ('tracker_parameters', 'replay_parameters'):
        dictionary = function(tree, name).body[-1].value
        for key, value in zip(dictionary.keys, dictionary.values):
            if isinstance(value, ast.Constant):
                assert type(value.value) is declared[key.value], (name, key.value)


def test_the_real_camera_is_the_default_of_the_replay():
    replay = replay_values()
    assert replay['camera.fov_deg'] == '71.51'
    assert (replay['show_video'], replay['profile']) == ('True', 'True')   # annotated image on, timing line on


def test_the_launch_names_the_node_that_setup_py_installs():
    tree = parse(ROOT / 'setup.py')
    entry_points = next(keyword.value for node in ast.walk(tree) if isinstance(node, ast.Call)
                        and getattr(node.func, 'id', '') == 'setup'
                        for keyword in node.keywords if keyword.arg == 'entry_points')
    scripts = [item.value for key, value in zip(entry_points.keys, entry_points.values)
               if key.value == 'console_scripts' for item in value.elts]
    assert 'airsim_replay_tracker_node = airsim_tracker.replay_tracker_node:main' in scripts
    nodes = [call for call in ast.walk(parse(LAUNCH / 'replay_launch.py'))
             if isinstance(call, ast.Call) and getattr(call.func, 'id', '') == 'Node']
    assert [next(keyword.value.value for keyword in call.keywords if keyword.arg == 'executable')
            for call in nodes] == ['airsim_replay_tracker_node']


def test_every_parameter_is_typed():
    """An untyped launch argument is read by YAML's rules; see _setting() in the launch file."""
    tree = parse(LAUNCH / 'replay_launch.py')
    for name in ('tracker_parameters', 'replay_parameters'):
        dictionary = function(tree, name).body[-1].value
        for key, value in zip(dictionary.keys, dictionary.values):
            if isinstance(value, ast.Constant):
                continue
            assert called(value, '_setting'), (name, key.value, ast.dump(value))


def test_every_launch_configuration_the_parameters_use_is_an_argument():
    tree = parse(LAUNCH / 'replay_launch.py')
    arguments = {item.elts[0].value for item in next(
        node for node in tree.body if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == 'ARGUMENTS' for target in node.targets)).value.elts}
    arguments.add('trace')
    used = {call.args[0].value for call in ast.walk(tree)
            if called(call, 'LaunchConfiguration') and isinstance(call.args[0], ast.Constant)}
    assert used <= arguments
    # and the names _setting() looks up are arguments too
    looked_up = {call.args[0].value for name in ('tracker_parameters', 'replay_parameters')
                 for call in ast.walk(function(tree, name))
                 if called(call, '_setting') and isinstance(call.args[0], ast.Constant)}
    assert looked_up <= arguments


def launch_module():
    pytest.importorskip('launch_ros')
    try:
        from ament_index_python.packages import get_package_share_directory
        get_package_share_directory('airsim_tracker')
    except Exception as error:  # not sourced: generate_launch_description() needs the share directory
        pytest.skip(f'needs the workspace sourced ({error})')
    spec = importlib.util.spec_from_file_location('replay_launch_under_test', LAUNCH / 'replay_launch.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def context_with_defaults(module, **overrides):
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument

    context = LaunchContext()
    context.launch_configurations.update({'video': '/tmp/recording.mov', **overrides})
    for action in module.generate_launch_description().entities:
        if isinstance(action, DeclareLaunchArgument):
            action.execute(context)                         # fills in what was not given
    return context


def evaluate(context, value):
    """A parameter value, a constant, one substitution or a list of them."""
    if hasattr(value, 'evaluate'):                         # launch_ros ParameterValue
        return value.evaluate(context)
    if isinstance(value, str) or not hasattr(value, 'perform') and not isinstance(value, (list, tuple)):
        return value
    from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions
    return perform_substitutions(context, normalize_to_list_of_substitutions(value))


def test_parameters_arrive_with_their_type_and_paths_are_not_parsed():
    module = launch_module()
    odd_path = '/tmp/a b:c (1) [x] #.mov'
    context = context_with_defaults(module, video=odd_path, bag='20261223', rate='2', lead='1e-3',
                                    frame_stride='2', exit_on_finish='false', yolo_interval='4',
                                    dcf_lambda='1e-4', yolo_conf_threshold='0.5', profile='0',
                                    intrinsics='fov')
    parameters = dict(module.tracker_parameters())
    parameters.update(module.replay_parameters())
    values = {name: evaluate(context, value) for name, value in parameters.items()}
    assert values['replay.video'] == odd_path and isinstance(values['replay.video'], str)
    assert values['replay.bag'] == '20261223' and isinstance(values['replay.bag'], str)
    assert (values['replay.rate'], values['replay.lead']) == (2.0, 1e-3)
    assert (values['replay.frame_stride'], values['yolo_interval']) == (2, 4)
    defaults = context_with_defaults(module).launch_configurations
    assert module._truthy(defaults['show_video']) and not module._truthy(defaults['record_images'])
    assert values['replay.exit_on_finish'] is False and values['profile'] is False
    assert values['dcf_lambda'] == pytest.approx(1e-4) and isinstance(values['dcf_lambda'], float)
    assert values['yolo_conf_threshold'] == 0.5 and values['replay.intrinsics'] == 'fov'
    assert values['replay.trace'] == os.path.join(context.launch_configurations['output_dir'], 'trace.jsonl')
    assert values['camera.fov_deg'] == pytest.approx(71.51) and isinstance(values['camera.fov_deg'], float)
    assert values['publish_prediction'] is False and values['target_class_id'] == 0
    assert (values['max_position_jump'], values['position_jump_size_ratio']) == (150.0, 1.0)


def test_the_video_is_required():
    module = launch_module()
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument
    (video,) = [action for action in module.generate_launch_description().entities
                if isinstance(action, DeclareLaunchArgument) and action.name == 'video']
    with pytest.raises(RuntimeError, match='video'):
        video.execute(LaunchContext())


def test_the_default_output_directory_is_under_ros_and_unique():
    module = launch_module()
    first = context_with_defaults(module).launch_configurations['output_dir']
    assert first.startswith(os.path.expanduser('~/.ros/airsim_tracker_replay') + os.sep)
    assert context_with_defaults(module).launch_configurations['output_dir'] != first


def test_the_launch_is_isolated_before_anything_starts():
    module = launch_module()
    entities = module.generate_launch_description().entities
    from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction, RegisterEventHandler
    from launch_ros.actions import Node
    context = context_with_defaults(module, domain_id='123')
    rest = [action for action in entities if not isinstance(action, DeclareLaunchArgument)]
    kinds = [type(action).__name__ for action in rest]
    assert kinds[:3] == ['SetEnvironmentVariable', 'SetEnvironmentVariable', 'UnsetEnvironmentVariable']
    environment = rest[:3]
    assert [(evaluate(context, action.name), evaluate(context, getattr(action, 'value', '')))
            for action in environment] == [
        ('ROS_DOMAIN_ID', '123'), ('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST'), ('ROS_LOCALHOST_ONLY', '')]
    node_at = next(index for index, action in enumerate(rest) if isinstance(action, Node))
    processes = [index for index, action in enumerate(rest)
                 if isinstance(action, (Node, OpaqueFunction, LogInfo))]
    assert all(rest.index(action) < min(processes) for action in environment)
    assert rest[node_at].node_executable == 'airsim_replay_tracker_node'
    # the node's exit handler is registered before the node
    handlers = [index for index, action in enumerate(rest) if isinstance(action, RegisterEventHandler)]
    assert handlers and max(handlers) < node_at


def test_a_process_that_exits_ends_the_launch_and_its_code_is_logged():
    module = launch_module()
    from launch.events import Shutdown
    actions = module._exited('replay node')(SimpleNamespace(returncode=3), None)
    assert [type(action).__name__ for action in actions] == ['LogInfo', 'EmitEvent']
    context = context_with_defaults(module)
    assert evaluate(context, actions[0].msg) == 'replay node exited with code 3'
    assert isinstance(actions[1].event, Shutdown)
    assert 'replay node exited (3)' in evaluate(context, actions[1].event.reason)


def test_an_unknown_launch_argument_or_a_bad_domain_stops_the_launch():
    module = launch_module()
    assert module._check_launch(context_with_defaults(module)) == []
    for name, value, message in (('rat', '2.0', 'unknown launch argument'), ('domain_id', '300', '0 to 232'),
                                 ('domain_id', '97abc', '0 to 232')):
        with pytest.raises(RuntimeError, match=message):
            module._check_launch(context_with_defaults(module, **{name: value}))


def test_the_output_bag_is_recorded_next_to_the_trace_unless_switched_off(tmp_path):
    module = launch_module()
    from launch.actions import ExecuteProcess

    def commands(**overrides):
        context = context_with_defaults(module, output_dir=str(tmp_path / 'out'), **overrides)
        started = module._record_outputs(context)
        processes = [action for action in started if isinstance(action, ExecuteProcess)]
        assert len(started) == 2 * len(processes)    # and one exit handler per recorder
        return [[evaluate(context, argument) for argument in action.cmd] for action in processes]

    assert commands(record_bag='False') == []
    assert os.path.isdir(tmp_path / 'out')                     # the trace needs it all the same
    shutil.rmtree(tmp_path / 'out')
    (command,) = commands()
    assert command[:7] == ['ros2', 'bag', 'record', '--storage', 'sqlite3', '--output',
                           str(tmp_path / 'out' / 'bag')]
    assert command[7:9] == ['--disable-keyboard-controls', '--topics']
    assert command[9:] == ['/fpv/target_bbox', '/fpv/target_los', '/fpv/tracker_state']
    assert os.path.isdir(tmp_path / 'out')                     # the trace goes there too
    (tmp_path / 'out' / 'bag').mkdir()                        # what the recorder leaves behind
    (again,) = commands()                                     # never the same bag directory twice
    assert again[6] == str(tmp_path / 'out' / 'bag_1')
    # the image goes into the bag only when asked for by name, with the image switched on
    (with_images,) = commands(show_video='True', record_images='True')
    assert with_images[9:] == ['/fpv/target_bbox', '/fpv/target_los', '/fpv/tracker_state', '/airsim/image_raw']
    (images_without_video,) = commands(show_video='False', record_images='True')
    assert images_without_video[9:] == ['/fpv/target_bbox', '/fpv/target_los', '/fpv/tracker_state']
