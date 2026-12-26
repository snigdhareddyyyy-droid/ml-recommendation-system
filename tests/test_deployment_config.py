import json
from pathlib import Path

import yaml


def test_deployment_has_independent_probes_and_readonly_bundle():
    container = yaml.safe_load(Path("k8s/deployment.yaml").read_text())["spec"]["template"]["spec"]["containers"][0]
    assert container["startupProbe"]["httpGet"]["path"] == "/ready"
    assert container["readinessProbe"]["httpGet"]["path"] == "/ready"
    assert container["livenessProbe"]["httpGet"]["path"] == "/live"
    mounts = {mount["mountPath"]: mount for mount in container["volumeMounts"]}
    assert all(mounts[path]["readOnly"] for path in ["/app/data", "/app/artifacts"])
    assert container["securityContext"]["runAsNonRoot"]
    assert {metric["type"] for metric in yaml.safe_load(Path("k8s/hpa.yaml").read_text())["spec"]["metrics"]} == {"Resource"}


def test_monitoring_has_real_request_series_and_error_alert():
    compose = yaml.safe_load(Path("docker-compose.yml").read_text())["services"]
    assert "api" not in compose["prometheus"].get("depends_on", {})
    rules = yaml.safe_load(Path("monitoring/alerts.yml").read_text())["groups"][0]["rules"]
    assert any('status=~"5.."' in rule["expr"] for rule in rules)
    dashboard = json.loads(Path("monitoring/grafana/dashboards/recsys_overview.json").read_text())
    assert any("recsys_ready" in target["expr"] for panel in dashboard["panels"] for target in panel["targets"])
    serving = set(Path("requirements-serving.txt").read_text().splitlines())
    full = set(Path("requirements.txt").read_text().splitlines())
    assert {line for line in serving if line and not line.startswith("#")} <= full
