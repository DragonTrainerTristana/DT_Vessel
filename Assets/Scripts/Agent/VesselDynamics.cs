using System.Collections;
using System.Collections.Generic;
using UnityEngine;

public class VesselDynamics : MonoBehaviour
{
    // 선박 물리 파라미터 (GlobalScale로 Awake에서 통일 적용).
    // ※ 1/10 스케일 (2026-04-24): 원본 length=10, beam=2, maxSpeed=5, accel/decel/brake
    public float length = 1.0f;
    public float beam = 0.2f;           // 선박 폭
    public float maxSpeed = 0.5f;
    public float maxTurnRate = 30.0f;   // 각도 - 스케일 무관
    public float dragCoefficient = 0.1f; // 물의 저항 계수 (1/T 차원, 무차원화됨 - 유지)

    public float accelerationRate = 0.05f;  // 가속률 (L/T² - s배)
    public float decelerationRate = 0.02f;  // 감속률
    public float brakeRate = 0.1f;          // 브레이크 감속률
    public float rudderEffectiveness = 1.5f; // 타 효과 계수 (무차원 - 유지)
    // 타속(steering-gear rudder rate, °/s). 실선 타기는 즉시 못 돎 → 1차 지연으로 깔작대기 방지.
    // 스케일 무관(각도/초). VesselAgent.Initialize에서 VESSEL_RUDDER_RATE env로 override 가능.
    public float rudderRate = 12.0f;
    
    // 동역학 상태
    private float currentSpeed = 0f;       // 현재 속도
    private float targetSpeed = 0f;        // 목표 속도
    private float rudderAngle = 0f;        // 실제 타각 (commanded로 rudderRate만큼 슬루)
    private float commandedRudderAngle = 0f; // 명령 타각 (정책이 세팅, 즉시)
    private float effectiveRudderAngle = 0f; // 유효 타각 (속도에 비례)
    private float yawRate = 0f;            // 회전 속도
    private bool isBraking = false;        // 브레이크 상태

    private Rigidbody rb;
    private bool scaleApplied = false;   // localScale/mass 중복 적용 방지

    private Vector3 initialPosition;
    private Quaternion initialRotation;

    // ★2026-12-31 VESSEL_DYN_PROFILE=imo: Python 학습기의 imo 움직임(config.dyn_profile_constants)과 같은 식·숫자.
    //   이 스위치 하나로 관측 370번째 숫자(최고 속력)·도착 거리·출발 방식도 같이 바뀐다(VesselAgent·VesselManager). 미설정 = 옛 동작 그대로.
    public static readonly bool Imo = string.Equals(System.Environment.GetEnvironmentVariable("VESSEL_DYN_PROFILE"), "imo",
                                                    System.StringComparison.OrdinalIgnoreCase);
    public const float SHIP_LENGTH = 14.18316f;        // 충돌 박스 길이 L [m] (config.SHIP_LEN_M)
    private const float R_FULL = 2f * SHIP_LENGTH;     // 전타 선회반경 = 2 L, 속력과 무관
    private const float FLEET_MAX_SPEED = 1.8f;        // 회전 숫자(관측 363번) 분모의 기준 속력

    public float CurrentSpeed { get { return currentSpeed; } }
    public float RudderAngle { get { return rudderAngle; } }
    public float CommandedRudderAngle { get { return commandedRudderAngle; } }
    public float YawRate { get { return yawRate; } }

    // 실제 최대 yaw rate (°/s): speedRatio=1일 때 최대값
    public float MaxYawRate { get { return Imo ? FLEET_MAX_SPEED / R_FULL * Mathf.Rad2Deg
                                              : maxTurnRate * rudderEffectiveness * (10.0f / length) * (beam / 2.0f); } }

    private void Awake()
    {
        // Prefab Inspector 값 무시하고 GlobalScale로 강제 덮어쓰기
        length = GlobalScale.LENGTH;
        beam = GlobalScale.BEAM;
        maxSpeed = GlobalScale.MAX_SPEED;
        accelerationRate = GlobalScale.ACCEL;
        decelerationRate = GlobalScale.DECEL;
        brakeRate = GlobalScale.BRAKE;
        rudderRate = GlobalScale.RUDDER_RATE; // 타속 기본값 (env override는 VesselAgent.Initialize)
        // maxTurnRate, dragCoefficient, rudderEffectiveness: 각도/무차원 - 유지
        if (Imo)
        {
            accelerationRate = 0.01f;
            decelerationRate = 0.004f;
            dragCoefficient = 0.005f;
            rudderRate = 3f;
        }
    }

    public void Initialize(Rigidbody rigidbody)
    {
        rb = rigidbody;

        if (rb != null && rb.gameObject != null)
        {
            initialPosition = rb.gameObject.transform.position;
            initialRotation = rb.gameObject.transform.rotation;

            // Transform localScale / mass는 최초 1회만 적용 (중복 적용 방지)
            if (!scaleApplied)
            {
                rb.gameObject.transform.localScale = GlobalScale.TRANSFORM_SCALE;
                rb.mass *= GlobalScale.MASS_SCALE;
                if (Imo)   // 프리팹의 충돌 박스는 뱃머리 쪽으로 0.16 m 치우침. Python 은 배 위치가 박스 한가운데
                {
                    BoxCollider box = rb.GetComponent<BoxCollider>();
                    box.center = new Vector3(box.center.x, box.center.y, 0f);
                }
                scaleApplied = true;
            }
        }

        ResetState();
    }

    public void ResetState()
    {
        currentSpeed = 0f;
        targetSpeed = 0f;
        rudderAngle = 0f;
        commandedRudderAngle = 0f;
        effectiveRudderAngle = 0f;
        yawRate = 0f;
        isBraking = false;

        if (rb != null)
        {
            rb.linearVelocity = Vector3.zero;
            rb.angularVelocity = Vector3.zero;
            // 위치/회전은 VesselManager.RespawnVessel()에서 설정하므로 여기서 덮어쓰지 않음
        }
    }

    public void UpdateDynamics(float deltaTime)
    {
        if (rb == null) return;
        
        // 1. 속도 업데이트
        if (isBraking)
        {
            // 브레이크 중이면 빠르게 감속
            currentSpeed = Mathf.MoveTowards(currentSpeed, 0f, brakeRate * deltaTime);
        }
        else if (targetSpeed > currentSpeed)
        {
            // 가속
            currentSpeed = Mathf.MoveTowards(currentSpeed, targetSpeed, accelerationRate * deltaTime);
        }
        else
        {
            // 일반 감속
            currentSpeed = Mathf.MoveTowards(currentSpeed, targetSpeed, decelerationRate * deltaTime);
        }
        
        // 2. 속도 제한
        currentSpeed = Mathf.Clamp(currentSpeed, 0f, maxSpeed);

        // 2-1. 타속(steering-gear) 슬루: 실제 타각이 명령 타각을 rudderRate(°/s)로 추종.
        //   순간 -30°→+30° 점프 불가 → 1차 지연으로 깔작대기(zig-zag) 물리적 차단. 속도 무관(기계 한계).
        rudderAngle = Mathf.MoveTowards(rudderAngle, commandedRudderAngle, rudderRate * deltaTime);

        // 3. 타(rudder) 효과 계산 - 속도에 비례
        float speedRatio = currentSpeed / maxSpeed;
        effectiveRudderAngle = rudderAngle * speedRatio;
        
        // 4. 회전 효과 계산
        float lengthFactor = 10.0f / length; // 길이에 반비례
        float beamFactor = beam / 2.0f;      // 폭에 비례
        float turnFactor = rudderEffectiveness * lengthFactor * beamFactor;
        
        // 5. 회전 속도(yaw rate) 업데이트
        yawRate = Imo ? rudderAngle / maxTurnRate * currentSpeed / R_FULL * Mathf.Rad2Deg
                      : effectiveRudderAngle * turnFactor;
        
        // 6. 물리 업데이트
        if (!float.IsNaN(currentSpeed) && !float.IsInfinity(currentSpeed))
        {
            // 전방 방향으로만 이동
            Vector3 forwardVelocity = rb.gameObject.transform.forward * currentSpeed;
            rb.linearVelocity = forwardVelocity;
            
            // 회전 적용
            if (!float.IsNaN(yawRate) && !float.IsInfinity(yawRate))
            {
                rb.gameObject.transform.Rotate(0, yawRate * deltaTime, 0);
            }
        }
        
        // 7. 항력(drag) 적용 - 항상 적용 (물의 저항)
        float dragEffect = dragCoefficient * deltaTime;
        if (targetSpeed >= 0.1f || isBraking)
            dragEffect *= 0.3f;  // 추력/브레이크 중에도 약한 항력 적용
        currentSpeed *= (1.0f - dragEffect);
    }
    public void SetRudderAngle(float angle)
    {
        // 정책은 "명령 타각"만 세팅. 실제 타각은 UpdateDynamics에서 rudderRate로 슬루.
        commandedRudderAngle = Mathf.Clamp(angle, -maxTurnRate, maxTurnRate);
    }
    

    public void SetTargetSpeed(float speed)
    {
        targetSpeed = Mathf.Clamp(speed, 0f, maxSpeed);
    }

    /// <summary>가속 없이 이 속력에서 바로 출발 (imo 전용, Python _respawn 과 같음).</summary>
    public void StartAtSpeed(float speed)
    {
        SetTargetSpeed(speed);
        currentSpeed = targetSpeed;
    }

    public void SetBraking(bool brake)
    {
        isBraking = brake;
    }
} 