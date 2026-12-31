"""Scratch probe: can today's ships be driven from only what Unity sends?
A = stand-in for Unity (our Python simulator; it hands over only the 369 numbers per ship that VesselAgent.cs sends, plus top speed).
B = connection layer: rebuilds the ship state from those numbers, then runs the unchanged message / steering / rule code.
Every decision compares everything the network reads (and its output) between 'direct' (A's true state) and 'through the link' (B)."""
import os, sys, time
sys.path.insert(0, os.environ['VESSEL_PY_DIR'])          # Python/ folder of feat/fig1-latent bca4ad3
import torch
torch.set_num_threads(2)
import vessel_gym as vg
from ckpt_io import restore_policy, make_env_from_snapshot
from vessel_gym_train import comm_gather, parse_obs, FrameStack

ship, T, E, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), 16
broken = sys.argv[4] if len(sys.argv) > 4 else ''            # control: 'topspeed' = link does not know top speed
r = restore_policy(os.path.join(os.environ['VESSEL_CKPT_DIR'], f'qr_{ship}_s43.pt'), 'cpu', arm='ON', max_partners=8, tag='[probe]')
pol, K = r.policy, r.max_partners
A, B = (make_env_from_snapshot(r.snap, device='cpu', num_envs=E, seed=s, n_vessels=N, tag='[probe]') for s in (5, 6))
A.enable_role_tracker(); B.enable_role_tracker()
term = {}
_orig = A._respawn
def _hook(mask, initial=False, col_any=None):                 # Unity's last observation of a finished run
    if not initial:
        term['o'] = vg.VesselBatchEnv._build_obs(A, torch.zeros(E, N, 360))
    return _orig(mask, initial=initial, col_any=col_any)
A._respawn = _hook

def sync(env, o, vmax):
    """369 numbers + top speed -> ship state."""
    vmax = torch.ones_like(vmax) if broken == 'topspeed' else vmax
    env.pos, env.heading, env.max_speed = o[..., 366:368].clone(), o[..., 364] * 180.0, vmax.clone()
    env.speed, env.rudder = o[..., 362] * env.max_speed, o[..., 365] * vg.MAX_TURN_RATE
    d = vg.GOAL_NORM_K * o[..., 360] / (1.0 - o[..., 360])
    b = (env.heading + o[..., 361] * 180.0) * vg.DEG
    env.goal = env.pos + d.unsqueeze(-1) * torch.stack([torch.sin(b), torch.cos(b)], -1)

def own_sit(env, o):
    o = o.clone(); o[..., 368] = env.situation.to(o.dtype); return o

def look(env, fs, o):
    radar, goal, self_s, sit = parse_obs(o)
    x = fs.get()
    om, p = comm_gather(pol, env, x, goal, self_s, sit, K)
    _, _, mean, _ = pol.ctr_actor(x, goal, self_s, om, sit)
    return dict(radar=x, goal=goal, own=self_s, sit=sit.float(), partner_mask=p[3], partner_fields=p[4], action=torch.tanh(mean) if MEAN_IS_RAW else mean)

MEAN_IS_RAW = True
g = torch.Generator().manual_seed(1)
with torch.no_grad():
    oA = A.reset(); B.reset()
    sync(B, oA, A.max_speed); B.target_speed = B.speed.clone(); B.cmd_rudder = torch.zeros_like(B.speed)
    B._update_situation(); B._rp.reset()
    oB = own_sit(B, oA)
    fA, fB = FrameStack(E, N, 'cpu'), FrameStack(E, N, 'cpu')
    fA.reset_all(parse_obs(oA)[0]); fB.reset_all(parse_obs(oB)[0])
    worst, off, tot = {}, {}, {}
    st = dict(pos=0.0, goal=0.0, speed=0.0)
    ends = torch.zeros(5, dtype=torch.long); near = 0; judged = [0, 0]; failed = [0, 0]; far = 0
    t0 = time.time()
    for t in range(T):
        a, b = look(A, fA, oA), look(B, fB, oB)
        for k in a:
            d = (a[k] - b[k]).abs()
            worst[k] = max(worst.get(k, 0.0), float(d.max())); off[k] = off.get(k, 0) + int((d > 1e-2).sum()); tot[k] = tot.get(k, 0) + d.numel()
        near += int((A.situation > 0).sum()); far += int(a['partner_mask'].sum())
        st['pos'] = max(st['pos'], float((A.pos - B.pos).abs().max())); st['goal'] = max(st['goal'], float((A.goal - B.goal).abs().max()))
        st['speed'] = max(st['speed'], float((A.speed - B.speed).abs().max()))
        act = (b['action'] + torch.tensor([0.0, 0.6]) + 0.3 * torch.randn(E, N, 2, generator=g)).clamp(-1, 1)   # varied manoeuvres, same for both
        eff = B.effective_actions(act)                         # our own steering code turns the course into a rudder command
        tg = B.goal - B.pos
        pc, po = torch.atan2(tg[..., 0], tg[..., 1]) / vg.DEG + act[..., 0] * vg.COURSE_ACT_DEG, act[..., 0]
        A.effective_actions = lambda _a: eff                   # 'Unity' receives only rudder + speed commands
        term.clear()
        o2, _, done, outc = A.step(act)
        end = torch.where(done.unsqueeze(-1), term['o'], o2) if term else o2
        B._apply_action(eff); B.plan_course, B.plan_offset = pc, po
        sync(B, end, B.max_speed); B._update_situation(); B._rp.update(B, B._last_pw, outc)
        for i, e in enumerate((A, B)):
            judged[i] += int(e._rp.events['judged'].sum()); failed[i] += int(e._rp.events['fail'].sum())
        sync(B, o2, A.max_speed)
        z = torch.zeros_like(B.speed)
        B.target_speed = torch.where(done, B.speed, B.target_speed); B.cmd_rudder = torch.where(done, z, B.cmd_rudder)
        B.plan_course = torch.where(done, B.heading, B.plan_course); B.plan_offset = torch.where(done, z, B.plan_offset)
        B._update_situation()
        oA, oB = o2, own_sit(B, o2)
        fA.push(parse_obs(oA)[0], done); fB.push(parse_obs(oB)[0], done)
        ends += torch.bincount(outc.flatten(), minlength=5)
print(f'== ship={ship} broken={broken or "-"} decisions={T} x {E*N} ships, {time.time()-t0:.0f} s')
print('   ended runs: arrive/ship collision/wall/timeout =', ends[1:].tolist(), '| ship-decisions in an encounter', near, '| partner slots seen', far)
print('   state rebuilt, worst error: position %.2e m, goal %.2e m, speed %.2e m/s' % (st['pos'], st['goal'], st['speed']))
for k in worst:
    print(f'   {k:15s} worst difference {worst[k]:.2e} | off by more than 0.01: {off[k]} of {tot[k]}')
print('   COLREGs judge: judged pairs direct/link', judged, 'failed', failed)
