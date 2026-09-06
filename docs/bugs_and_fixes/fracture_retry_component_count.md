# Fracture Retry Failure: Component Count

## Symptoms

The one-object fracture test repeatedly ends with:

```text
processor.errors.MeshBreakMaxRetriesError
```

Debug output may show a valid surface-area target, for example:

```text
Removed 0.086%% surface_area
Restoration has 20 components
Decreasing tangent defect footprint
```

The `0.086` value is a ratio, meaning `8.6%`, which is inside the intended
`5%` to `10%` range.

## Cause

The direct test helper used the default `num_components=1`. That enabled a
restoration-component constraint intended for other object types. A shallow
surface defect can naturally produce multiple restoration components, so the
retry loop rejected otherwise valid fractures and kept changing the footprint.

This was especially misleading because the logs showed the surface-area target
was already valid.

## Resolution

Surface fracture generation should use:

```python
num_components=None
```

The production pipeline already passes `None`. The one-object test script must
also explicitly pass `num_components=None` to `breaker()` so it follows the
same behavior.

## Diagnostic Guidance

- `Removed 0.05` means `5%`, not `0.05%`.
- `Removed 0.086` means `8.6%` and is within the target range.
- For surface-area mode, restoration component count should not control retry
  behavior.
- Enable debug logging in the one-object test when diagnosing future failures.
