d='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/trap/analytic_ik/'
s=open(d+'solver_fix.py').read()
s=s.replace("        self.stats['ticks'] += 1\n","        self.stats['ticks'] += 1\n        self.dbg = dict()\n",1)
s=s.replace("                                self.stats['flip'] = self.stats.get('flip', 0) + 1\n","                                self.stats['flip'] = self.stats.get('flip', 0) + 1\n                                self.dbg['flip']=True\n",1)
s=s.replace("                                self.stats['cut'] = self.stats.get('cut', 0) + 1\n","                                self.stats['cut'] = self.stats.get('cut', 0) + 1\n                                self.dbg['cut']=True\n",1)
a="                            near = cln_h or float(np.max(np.abs(df))) < float(np.max(np.abs(np.array(qn_h) - q)))\n"
s=s.replace(a,a+"                            self.dbg.update(fl_al=round(al/(nc*dt),3), fl_off=round(off/(nc*dt),3), df=round(float(np.max(np.abs(df))),3), dn=round(float(np.max(np.abs(np.array(qn_h)-q))),3), cln=cln_h, near=near)\n")
a="                        if not clf:\n                            df = np.array(qf) - q\n"
s=s.replace(a,"                        self.dbg['flip_cl']=clf\n"+a)
s=s.replace("                if best_pr < self.starve * nc * dt:\n","                self.dbg['starve_chk']=round(best_pr/(nc*dt),3)\n                if best_pr < self.starve * nc * dt:\n",1)
open(d+'solver_fixdbg.py','w').write(s)
